"""The drafter of Inkling 2 Mini (mtp.safetensors of the checkpoint; docs/INKLING2_PLAN.md phase 6): DSpark /
DFlash block drafting with a recurrent Markov head, as SGLang runs it (python/sglang/srt/models/inkling2_mtp.py
on dspark.py and dflash.py, the RNN ops of sglang/kernels/ops/speculative/inkling2_mtp.py; SGLang at 8171e9a4,
in ~/models/Inkling-2-Mini-ref/sglang). Apache License 2.0; Copyright the SGLang authors; see
THIRD_PARTY_NOTICES.md. The float32 NumPy reference:

- The taps: for each position the target has run, its stream entering visits 5, 23, 41 and its final normed
  state (mtp_config target_layer_ids [5, 23, 41, 48]: SGLang's state.partial before layer i of Inkling 2 Small's
  48 layers, here of Mini's 48 visits; TAPS), [4, 2304].
- The context of drafter layer i: mix = sum over the taps of softmax(fuse_weight)[i] times each, RMS-normed with
  layer i's dflare_norm; K = rope(k_norm_ctx(k_proj_ctx(mix))) and V = v_proj_ctx(mix) of the position.
- A draft from the anchor (the target's last token, at p0 = the positions it has run): the block [the anchor's
  embedding (the target's, after embed_norm), mask_embed x 7] at p0 .. p0 + 7 through 3 Qwen3 layers (24 query
  heads over 8 key heads of 128, q and k norms, NEOX rope of theta 1e6, SwiGLU of 9216). Layer 1 (full) attends
  the whole context and the whole block (not causal); layers 0 and 2 (local) the 1024 context positions before
  the block's start and the whole block (not causal either: vLLM's Inkling2 DSpark, vllm/models/inkling2/nvidia/
  dspark.py, "bidirectional block attention ... local layers see sliding_window_size positions before the block
  start", and llama.cpp's; SGLang's DFlash defaults made a sliding layer causal: local_causal=True, with 1023
  positions). The final norm gives h.
- The Markov head, for rows i = 1 .. 7 in order (row i drafts the token at p0 + i; sample_from_anchor off):
  inputs [state, markov_w1[prev], h_i, f_rnn] (prev: the anchor, then the last draft; f_rnn: the taps of the
  last position run mixed with softmax(fuse_weight)[3] and the head's dflare_norm; state starts at 0);
  rnn_proj gives gate g, candidate c, output o (256 each): state = sigmoid(g) state + (1 - sigmoid(g)) tanh(c),
  latent = tanh(o); logits = softcap(h_i unembed^T + fold latent + fold_b, 30) (fold = unembed hidden_out,
  fold_b = unembed hidden_out.bias, made in float64 once); the draft is the argmax.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from reclank.formats.safetensors import SafeTensors

TAPS = (5, 23, 41, 48)


def _rms(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def _rope(x, pos, theta):
    """NEOX rope over the last dim (x [..., n, hd]; pos [n])."""
    hd = x.shape[-1]
    inv = theta ** (-np.arange(0, hd // 2, dtype=np.float64) * 2.0 / hd)
    ang = np.asarray(pos, np.float64)[:, None] * inv[None]
    c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    a, b = x[..., :hd // 2], x[..., hd // 2:]
    return np.concatenate([a * c - b * s, b * c + a * s], axis=-1)


def _softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class InklingDSpark:
    """The NumPy reference: taps(positions, rows) the target's taps; draft(anchor, p0) 7 drafts. embed(ids): the
    target's normed embedding rows; unembed: the target's head [vocab, hidden] (float32)."""

    def __init__(self, path, embed, unembed, embed_norm=True, markov_hidden="h", local_causal=False, markov=True):
        """(the variants of scripts/inkling2_dspark_reference.py: markov_hidden "h" (after the final norm) or "x"
        (before it); local_causal: the local layers causal in the block, over the 1023 positions before it (the
        reading of SGLang's defaults before vLLM's code); markov False: the base logits only)"""
        self.markov_hidden, self.local_causal, self.markov = markov_hidden, local_causal, markov
        path = os.path.expanduser(path)
        cfg = json.load(open(os.path.join(path, "config.json")))
        mc = cfg["mtp_config"]
        self.cfg = mc
        self.H, self.L = mc["hidden_size"], mc["num_hidden_layers"]
        self.nh, self.nkv, self.hd = mc["num_attention_heads"], mc["num_key_value_heads"], mc["head_dim"]
        self.eps, self.theta = mc["rms_norm_eps"], mc["rope_theta"]
        self.local = set(mc["local_layer_ids"])
        self.window, self.block = mc["sliding_window_size"], mc["block_size"]
        self.rank = mc["markov_rank"]
        self.cap = cfg["text_config"]["final_logit_softcapping"]
        self.st = SafeTensors(os.path.join(path, "mtp.safetensors"))
        self.w = {n: np.ascontiguousarray(self.st.get(n, dtype=np.float32)) for n in self.st.names()}
        self.alpha = _softmax(self.w["fuse_weight"].astype(np.float64), axis=-1).astype(np.float32)  # [4, 4]
        self.embed, self.unembed = embed, unembed
        hw = self.w["markov_head.hidden_out.weight"].astype(np.float64)
        self.fold = (unembed.astype(np.float64) @ hw).astype(np.float32)                 # [vocab, 256]
        self.fold_b = (unembed.astype(np.float64) @ self.w["markov_head.hidden_out.bias"].astype(np.float64)
                       ).astype(np.float32)
        self.kv = [None] * self.L          # (K [n, nkv, hd] roped, V [n, nkv, hd]) of the context
        self.n = 0
        self.f_rnn = None

    def _mix(self, taps, row, norm):
        a = self.alpha[row]
        return _rms(np.einsum("k,tkh->th", a, taps), self.w[norm], self.eps)

    def inject(self, taps, positions):
        """The context of the positions run: taps [t, 4, H] of positions [t] (after those before)."""
        for i in range(self.L):
            p = "layers.%d." % i
            mix = self._mix(taps, i, p + "dflare_norm.weight")
            k = (mix @ self.w[p + "self_attn.k_proj_ctx.weight"].T).reshape(-1, self.nkv, self.hd)
            v = (mix @ self.w[p + "self_attn.v_proj_ctx.weight"].T).reshape(-1, self.nkv, self.hd)
            k = _rope(_rms(k, self.w[p + "self_attn.k_norm_ctx.weight"], self.eps).transpose(1, 0, 2),
                      positions, self.theta).transpose(1, 0, 2)
            if self.kv[i] is None:
                self.kv[i] = (k, v)
            else:
                self.kv[i] = (np.concatenate([self.kv[i][0], k]), np.concatenate([self.kv[i][1], v]))
        self.n = int(positions[-1]) + 1
        self.f_rnn = self._mix(taps[-1:], self.L, "markov_head.dflare_norm.weight")[0]

    def _layer(self, i, x, p0):
        p = "layers.%d." % i
        a = p + "self_attn."
        B = x.shape[0]
        pos = np.arange(p0, p0 + B)
        h = _rms(x, self.w[p + "input_layernorm.weight"], self.eps)
        q = (h @ self.w[a + "q_proj.weight"].T).reshape(B, self.nh, self.hd)
        k = (h @ self.w[a + "k_proj.weight"].T).reshape(B, self.nkv, self.hd)
        v = (h @ self.w[a + "v_proj.weight"].T).reshape(B, self.nkv, self.hd)
        q = _rope(_rms(q, self.w[a + "q_norm.weight"], self.eps).transpose(1, 0, 2), pos, self.theta)
        k = _rope(_rms(k, self.w[a + "k_norm.weight"], self.eps).transpose(1, 0, 2), pos, self.theta)
        kc, vc = self.kv[i]
        n = kc.shape[0]
        K = np.concatenate([kc.transpose(1, 0, 2), k], axis=1)          # [nkv, n + B, hd]
        V = np.concatenate([vc.transpose(1, 0, 2), v.transpose(1, 0, 2)], axis=1)
        rep = self.nh // self.nkv
        K, V = np.repeat(K, rep, axis=0), np.repeat(V, rep, axis=0)
        sc = np.einsum("hqd,hkd->hqk", q, K) / math.sqrt(self.hd)
        ok = np.ones((B, n + B), bool)
        if i in self.local:
            # the context keys of the window before the block's start (window_anchor_at_start): 1024 positions (1023
            # and the block causal with local_causal)
            kpos = np.arange(n)
            ok[:, :n] = (p0 - kpos) < self.window if self.local_causal else (p0 - kpos) <= self.window
            if self.local_causal:
                ok[:, n:] = np.tril(np.ones((B, B), bool))
        sc = np.where(ok[None], sc, -np.inf)
        o = np.einsum("hqk,hkd->qhd", _softmax(sc), V).reshape(B, -1)
        x = x + o @ self.w[a + "o_proj.weight"].T
        h = _rms(x, self.w[p + "post_attention_layernorm.weight"], self.eps)
        g, u = h @ self.w[p + "mlp.gate_proj.weight"].T, h @ self.w[p + "mlp.up_proj.weight"].T
        return x + (g / (1 + np.exp(-g)) * u) @ self.w[p + "mlp.down_proj.weight"].T

    def draft(self, anchor, p0=None):
        """7 drafts after the anchor token at p0 (default: the context's end). Returns (tokens, logits)."""
        p0 = self.n if p0 is None else p0
        x = np.repeat(self.w["mask_embed"][None], self.block, axis=0).copy()
        x[0] = self.embed([anchor])[0]
        for i in range(self.L):
            x = self._layer(i, x, p0)
        h = _rms(x, self.w["norm.weight"], self.eps)
        state = np.zeros(self.rank, np.float32)
        prev, toks, logits = int(anchor), [], []
        W, Wb = self.w["markov_head.rnn_proj.weight"], self.w["markov_head.rnn_proj.bias"]
        for i in range(1, self.block):
            hm = h[i] if self.markov_hidden == "h" else x[i]
            inp = np.concatenate([state, self.w["markov_head.markov_w1.weight"][prev], hm, self.f_rnn])
            pr = W @ inp + Wb
            g, c, o = pr[:self.rank], pr[self.rank:2 * self.rank], pr[2 * self.rank:]
            gate = 1.0 / (1.0 + np.exp(-g))
            state = gate * state + (1.0 - gate) * np.tanh(c)
            latent = np.tanh(o)
            lg = h[i] @ self.unembed.T
            if self.markov:
                lg = lg + self.fold @ latent + self.fold_b
            lg = np.tanh(lg / self.cap) * self.cap
            prev = int(np.argmax(lg))
            toks.append(prev)
            logits.append(lg)
        return toks, np.stack(logits)

"""Nemotron-Labs-Sigma: the config, the diffusion's small parts, and the NumPy float32 reference.

Ported from the checkpoint's own code (modeling_nemotron_labs_sigma.py,
configuration_nemotron_labs_sigma.py; NVIDIA Open Model License; Copyright (c) 2026,
NVIDIA CORPORATION). See THIRD_PARTY_NOTICES.md and docs/SIGMA_PLAN.md.

The backbone is a Ministral-style decoder (34 layers, hidden 4096, 32 query heads and 8 KV heads
of 128, SwiGLU 14336, RMS norms, YaRN rope). It is used two ways:

    encode    committed tokens (the prompt, a finished block), causal; their keys and values go
              into the cache
    denoise   a block of B noisy rows at the positions after the cache: the rows see the whole
              cache and each other (no mask); the cache is not written. The unconditional pass of
              classifier-free guidance sees the block alone (no cache).

A denoise row's input is not a token's embedding: it is the block's latent z (16 values a row)
over its standard deviation, through replaid_input_linear, plus the self-conditioning estimate
(the last step's conditional mean) through replaid_selfcond_linear, plus the embedding of the
step's gamma (the negative log-SNR) through replaid_gamma_linear (Diffusion.inputs). The head is
diffusion_head (no tie) plus the "output prior" (alpha / sigma^2) z E^T, where E is the unit-row
token table of 16 values (replaid_embedding_matrix). The softmax of the logits times E is the
estimate of the clean latent.

The noise range: the checkpoint holds gamma_bounds.endpoint_values (-5.057, 4.907) and the
Bernstein schedule's increments (the "projected_bernstein" form). Its config.json does not name
that form, so the released code builds the legacy modules, whose keys the checkpoint does not
have. This port takes the checkpoint's endpoints (docs/SIGMA_PLAN.md, section 2).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from reclank.core import ops
from reclank.formats.safetensors import Shards


class Config:
    """config.json of the checkpoint."""

    def __init__(self, path):
        raw = json.load(open(os.path.join(path, "config.json")))
        assert raw.get("model_type") == "nemotron_labs_sigma", raw.get("model_type")
        self.raw = raw
        self.vocab = raw["vocab_size"]
        self.H = raw["hidden_size"]
        self.inter = raw["intermediate_size"]
        self.L = raw["num_hidden_layers"]
        self.heads = raw["num_attention_heads"]
        self.kvh = raw["num_key_value_heads"]
        self.hd = raw.get("head_dim") or self.H // self.heads
        self.eps = float(raw["rms_norm_eps"])
        self.max_pos = int(raw["max_position_embeddings"])
        self.rope = dict(raw.get("rope_parameters") or raw["rope_scaling"])
        self.rope.setdefault("rope_theta", raw.get("rope_theta", 1e6))
        self.ed = raw["embed_dim"]
        self.block = raw["block_size"]
        self.selfcond = bool(raw.get("replaid_selfcond", True))
        self.prior = not raw.get("replaid_disable_output_prior", False)
        self.time_cond = not raw.get("replaid_disable_time_conditioning", False)
        assert raw.get("hidden_act", "silu") == "silu"
        # the distilled (Phased DMD) variants: a fixed sampler of native_nfe steps
        self.native = raw.get("native_family") == "phased_dmd"
        self.native_nfe = raw.get("native_nfe")
        # the long-context query scale 1 + beta log(1 + floor(pos / orig)) is 1 below orig
        self.orig_max = int(self.rope["original_max_position_embeddings"])


def yarn_inv_freq(cfg):
    """The rope's angles a position (hd / 2), float32, as _yarn_inv_freq builds them in torch: the
    factor is max_position_embeddings / original_max_position_embeddings (4096 / 16384), not the
    config's nominal factor."""
    p = cfg.rope
    base = float(p["rope_theta"])
    dim = cfg.hd
    orig = float(p["original_max_position_embeddings"])
    factor = np.float32(cfg.max_pos / orig)
    pos_freqs = np.float32(base) ** (np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim))
    extra = (np.float32(1.0) / pos_freqs).astype(np.float32)
    inter = (np.float32(1.0) / (factor * pos_freqs)).astype(np.float32)

    def corr(rot):
        return dim * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(base))
    low = max(math.floor(corr(float(p["beta_fast"]))), 0)
    high = min(math.ceil(corr(float(p["beta_slow"]))), dim - 1)
    ramp = (np.arange(dim // 2, dtype=np.float32) - np.float32(low)) / np.float32(max(high - low, 0.001))
    ef = (np.float32(1.0) - np.clip(ramp, 0.0, 1.0)).astype(np.float32)
    return (inter * (np.float32(1.0) - ef) + extra * ef).astype(np.float32)


def attention_scaling(cfg):
    """The YaRN mscale of the cos and sin tables (1.0 for this checkpoint: mscale = mscale_all_dim)."""
    p = cfg.rope

    def ms(scale, m):
        return 0.1 * m * math.log(scale) + 1.0 if scale > 1.0 else 1.0
    return ms(p["factor"], p["mscale"]) / ms(p["factor"], p["mscale_all_dim"])


def rope_tables(cfg, inv, pos):
    """cos and sin (rows, hd / 2) of positions: float32 angles pos * inv, as the reference's."""
    f = (np.asarray(pos, np.float32)[:, None] * inv[None, :]).astype(np.float32)
    s = np.float32(attention_scaling(cfg))
    return (np.cos(f) * s).astype(np.float32), (np.sin(f) * s).astype(np.float32)


def gamma_embed(gamma, dim=64):
    """_gamma_embed: sin and cos of gamma times 32 frequencies exp(linspace(-5, 5)), float32."""
    freqs = np.exp(np.linspace(-5.0, 5.0, dim // 2, dtype=np.float32)).astype(np.float32)
    ang = freqs[None, :] * np.asarray(gamma, np.float32).reshape(-1, 1)
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=-1).astype(np.float32)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class Diffusion:
    """The small parts of the diffusion (float32 as the reference makes them): the unit-row token
    table E, the input, self-conditioning and gamma linears, the gamma bounds; the inputs of a
    denoise pass, the gamma grids and the transitions (float64, as the reference's sampler)."""

    def __init__(self, W, cfg):
        self.cfg = cfg
        m = np.asarray(W.get("replaid_embedding_matrix.matrix"), np.float32)
        nrm = np.sqrt(np.sum(m.astype(np.float32) ** 2, axis=1, keepdims=True, dtype=np.float32))
        self.E = np.ascontiguousarray(m / (nrm + np.float32(1e-8)), np.float32)
        self.Et = np.ascontiguousarray(self.E.T)
        f = lambda n: np.ascontiguousarray(W.get(n), np.float32)  # noqa: E731
        self.w_in = f("replaid_input_linear.weight")            # (H, ed)
        self.w_sc = f("replaid_selfcond_linear.weight") if cfg.selfcond else None
        self.w_g = f("replaid_gamma_linear.weight")             # (H, 64)
        names = set(W.names())
        if "gamma_bounds.endpoint_values" in names:
            g = np.asarray(W.get("gamma_bounds.endpoint_values"), np.float64)
            self.gamma0, self.gamma1 = float(g[0]), float(g[1])
        else:
            self.gamma0 = float(np.asarray(W.get("gamma_bounds.gamma_0"), np.float64).reshape(-1)[0])
            self.gamma1 = float(np.asarray(W.get("gamma_bounds.gamma_1"), np.float64).reshape(-1)[0])
        # gamma0, gamma1 as float32 values (the parameters' own), in float64 as the sampler uses them
        self.gamma0 = float(np.float32(self.gamma0))
        self.gamma1 = float(np.float32(self.gamma1))

    # ---- a denoise pass's inputs --------------------------------------------------------------
    def inputs(self, z, gamma, sc=None):
        """The rows of the backbone for the block's latent z (B, ed; float64) at gamma (a float64
        value): (h, h_u), each (B, H) float32. h has the self-conditioning sc (B, ed: the last
        step's conditional mean, or None), h_u (the unconditional pass's) has not."""
        ed = self.cfg.ed
        a2, s2 = _sigmoid(-gamma), _sigmoid(gamma)
        zvar = a2 / ed + s2
        x_in = (np.asarray(z, np.float64) / math.sqrt(zvar)).astype(np.float32)
        h = x_in @ self.w_in.T
        h_u = h
        if self.cfg.time_cond:
            temb = gamma_embed(np.full(len(z), np.float32(gamma)), 64) @ self.w_g.T
        if self.w_sc is not None and sc is not None:
            h = h + (np.asarray(sc, np.float32) * np.float32(math.sqrt(ed))) @ self.w_sc.T
        if self.cfg.time_cond:
            h = h + temb
            h_u = h_u + temb
        return np.ascontiguousarray(h, np.float32), np.ascontiguousarray(h_u, np.float32)

    def prior(self, z, gamma):
        """The output prior's rows (B, ed) float32: (alpha / sigma^2) z (zeros when the config turns
        the prior off); the head adds prior @ E^T."""
        if not self.cfg.prior:
            return np.zeros(np.shape(z), np.float32)
        a = math.sqrt(_sigmoid(-gamma))
        return (np.float32(a / _sigmoid(gamma)) * np.asarray(z, np.float32)).astype(np.float32)

    # ---- the grids and the transitions --------------------------------------------------------
    def grid(self, steps, schedule="log_snr", rho=7.0):
        """The gammas of steps + 1 evaluations, from gamma1 (noisy) to gamma0 (clean), float64."""
        g0, g1 = self.gamma0, self.gamma1
        if schedule == "log_snr":
            return np.linspace(g1, g0, steps + 1, dtype=np.float64)
        assert schedule == "edm_sigma", schedule
        smax, smin = math.exp(g1 / 2.0), math.exp(g0 / 2.0)
        i = np.arange(steps + 1, dtype=np.float64)
        sigma = (smax ** (1.0 / rho) + i / max(steps, 1) * (smin ** (1.0 / rho) - smax ** (1.0 / rho))) ** rho
        return 2.0 * np.log(np.maximum(sigma, 1e-30))

    @staticmethod
    def step(z, x, gt, gs, sampler, score_temp, noise=None):
        """The transition from gamma gt to gs: z (B, ed) float64, x the (guided) estimate of the clean
        latent; noise (B, ed) float64 for ddpm and fresh_x0. Return the new z."""
        a2t = _sigmoid(-gt)
        st = math.sqrt(_sigmoid(gt))
        at = math.sqrt(a2t)
        x64 = np.asarray(x, np.float64)
        eps = (z - at * x64) / max(st, 1e-8)
        if score_temp != 1.0:
            eps = eps / float(score_temp)
            x64 = (z - st * eps) / max(at, 1e-8)
        a2s = _sigmoid(-gs)
        a_s = math.sqrt(a2s)
        s_s = math.sqrt(_sigmoid(gs))
        if sampler == "ddpm":
            c = -math.expm1(gs - gt)
            return (1.0 - c) * math.sqrt(a2s / a2t) * z + c * a_s * x64 + math.sqrt(max(c * (1.0 - a2s), 0.0)) * noise
        if sampler == "fresh_x0":
            return a_s * x64 + s_s * noise
        return a_s * x64 + s_s * eps


def softmax_mean(logits, E):
    """softmax(logits) @ E, float32 (the estimate of the clean latent)."""
    z = logits - logits.max(-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(-1, keepdims=True)
    return (p @ E).astype(np.float32)


class SigmaRef:
    """The NumPy float32 reference: the checkpoint's bfloat16 weights as float32 (keep: all of them
    in memory, 34 GB; else each layer read for each pass), a float32 cache of max_len + B rows."""

    def __init__(self, path, max_len=4096, keep=True):
        self.cfg = cfg = Config(path)
        self.W = W = Shards(path)
        self.diff = Diffusion(W, cfg)
        self.inv = yarn_inv_freq(cfg)
        self.keep = keep
        self._layers = {}
        self.norm = np.ascontiguousarray(W.get("encoder.norm.weight"), np.float32)
        self._head = None
        self.max_len = max_len
        kv = cfg.kvh * cfg.hd
        self.K = np.zeros((cfg.L, max_len, kv), np.float32)
        self.V = np.zeros((cfg.L, max_len, kv), np.float32)
        self.n = 0
        self.held = []

    def reset(self):
        self.n = 0
        self.held = []

    def layer(self, i):
        w = self._layers.get(i)
        if w is not None:
            return w
        p = "encoder.layers.%d." % i
        g = lambda n: np.ascontiguousarray(self.W.get(p + n), np.float32)  # noqa: E731
        w = dict(ln_a=g("input_layernorm.weight"), ln_m=g("post_attention_layernorm.weight"),
                 q=g("self_attn.q_proj.weight"), k=g("self_attn.k_proj.weight"), v=g("self_attn.v_proj.weight"),
                 o=g("self_attn.o_proj.weight"), gate=g("mlp.gate_proj.weight"), up=g("mlp.up_proj.weight"),
                 down=g("mlp.down_proj.weight"))
        if self.keep:
            self._layers[i] = w
        return w

    def head(self):
        if self._head is None:
            self._head = np.ascontiguousarray(self.W.get("diffusion_head.weight"), np.float32)
        return self._head

    def embed(self, ids):
        return np.stack([self.W.get_row("encoder.embed_tokens.weight", int(t)) for t in ids]).astype(np.float32)

    @staticmethod
    def _rope(x, cos, sin, heads, hd):
        t = x.shape[0]
        x = x.reshape(t, heads, hd)
        h = hd // 2
        x1, x2 = x[..., :h], x[..., h:]
        c, s = cos[:, None, :], sin[:, None, :]
        return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1).reshape(t, heads * hd)

    def _attend(self, q, K, V, mask):
        """q (t, heads hd); K, V (s, kvh hd); mask (t, s) bool or None. Scale hd^-1/2."""
        cfg = self.cfg
        t, s = q.shape[0], K.shape[0]
        rep = cfg.heads // cfg.kvh
        qh = q.reshape(t, cfg.kvh, rep, cfg.hd).transpose(1, 2, 0, 3)          # kvh rep t hd
        kh = K.reshape(s, cfg.kvh, cfg.hd).transpose(1, 2, 0)                   # kvh hd s
        vh = V.reshape(s, cfg.kvh, cfg.hd).transpose(1, 0, 2)                   # kvh s hd
        sc = np.matmul(qh, kh[:, None]) * np.float32(cfg.hd ** -0.5)           # kvh rep t s
        if mask is not None:
            sc = np.where(mask[None, None], sc, np.float32(-np.inf))
        sc -= sc.max(-1, keepdims=True)
        np.exp(sc, out=sc)
        sc /= sc.sum(-1, keepdims=True)
        o = np.matmul(sc, vh[:, None])                                          # kvh rep t hd
        return o.transpose(2, 0, 1, 3).reshape(t, cfg.heads * cfg.hd).astype(np.float32)

    def _forward(self, x, pos, mode):
        """x (t, H) at positions pos. mode "encode": causal over the cache, writes it; "cond": the
        cache and the rows, no mask, no write; "uncond": the rows alone. Return the final normed
        rows."""
        cfg = self.cfg
        n, t = self.n, x.shape[0]
        cos, sin = rope_tables(cfg, self.inv, pos)
        if mode == "encode":
            mask = np.arange(n + t)[None, :] <= (n + np.arange(t))[:, None]
        else:
            mask = None
        for i in range(cfg.L):
            w = self.layer(i)
            h = ops.rms_norm(x, w["ln_a"], cfg.eps)
            q = self._rope(h @ w["q"].T, cos, sin, cfg.heads, cfg.hd)
            k = self._rope(h @ w["k"].T, cos, sin, cfg.kvh, cfg.hd)
            v = h @ w["v"].T
            if mode == "uncond":
                K, V = k, v
            else:
                K = np.concatenate([self.K[i, :n], k])
                V = np.concatenate([self.V[i, :n], v])
                if mode == "encode":
                    self.K[i, n:n + t] = k
                    self.V[i, n:n + t] = v
            a = self._attend(q, K, V, mask)
            x = x + a @ w["o"].T
            h = ops.rms_norm(x, w["ln_m"], cfg.eps)
            g = h @ w["gate"].T
            u = h @ w["up"].T
            x = x + ((g / (np.float32(1.0) + np.exp(-g))) * u) @ w["down"].T
        return ops.rms_norm(x, self.norm, cfg.eps)

    # ---- the engine interface (sampler.py) ----------------------------------------------------
    def encode(self, ids, want_hidden=False):
        """The committed ids at the end of the cache (causal); returns the final normed rows."""
        ids = [int(v) for v in ids]
        if not ids:
            return None
        assert self.n + len(ids) <= self.max_len
        pos = self.n + np.arange(len(ids))
        out = self._forward(self.embed(ids), pos, "encode")
        self.n += len(ids)
        self.held.extend(ids)
        return out

    def logits(self, hidden, prior):
        lg = hidden @ self.head().T
        if prior is not None:
            lg = lg + prior @ self.diff.Et
        return lg.astype(np.float32)

    def denoise(self, h, h_u, prior, want_logits=False):
        """A denoise pass of the block at positions n..n + B - 1: h (B, H) the conditional rows,
        h_u (or None: no guidance) the unconditional ones, prior (B, ed) the output prior's rows.
        Return dict: am (the conditional argmax), mean (the conditional estimate of the clean
        latent), mean_u (or None), and with want_logits the logits."""
        pos = self.n + np.arange(h.shape[0])
        lc = self.logits(self._forward(h, pos, "cond"), prior)
        out = dict(am=lc.argmax(-1).astype(np.int32), mean=softmax_mean(lc, self.diff.E), mean_u=None)
        if want_logits:
            out["logits"] = lc
        if h_u is not None:
            lu = self.logits(self._forward(h_u, pos, "uncond"), prior)
            out["mean_u"] = softmax_mean(lu, self.diff.E)
            if want_logits:
                out["logits_u"] = lu
        return out

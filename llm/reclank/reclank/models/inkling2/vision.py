"""The vision tower of Inkling 2 Mini (Inkling 2 Small's; docs/INKLING2_PLAN.md phase 7): the image processor and
the ViT, float32 NumPy on the CPU.

Ported from transformers PR 51050 (models/inkling2: Inkling2ImageProcessor, Inkling2VisionModel, and
vision_utils.get_vision_interpolation_indices_and_weights, get_vision_position_ids; Apache License 2.0; Copyright
2026 the HuggingFace Team); see THIRD_PARTY_NOTICES.md.

- **The processor:** no resize. The image (RGB; an alpha channel over a checkerboard of 204 and 153, 8 pixels a
  square) is padded to multiples of 40 with -1 on the 0-255 scale, then (x / 255 - 0.5) / 0.5, and cut into tiles
  of 40 x 40: one language token each (rows x columns of them; the template's image token stands for all of them),
  each 2 x 2 patches of 20.
- **The tower:**
  - the patches (1200 values each, the tile's 2 x 2 in order) times patch_embedding (no bias);
  - plus the 32 x 32 position table resampled bilinearly (align_corners off, border) to the grid of patches;
  - a class token (class_embedding + cls_position_embedding) before each image's patches;
  - pre_layernorm;
  - 23 layers: LayerNorm, attention over the image's tokens (16 heads of 64, q k v and the output with biases;
    the axial rope of theta 1e4: the patch's row and column, 1-indexed, the class token at 0, the frequencies of
    the column then of the row, each on a pair of interleaved values), + lambda_1 times it; LayerNorm, fc1, GELU
    (erf), fc2, + lambda_2 times it.
- **The merger:** each token's 4 patch rows (the class token dropped) as one row of 4096, linear_1 (no bias),
  GELU, linear_2, giving 2304. These replace the image tokens' embeddings (after embed_norm).

    v = InklingVision("~/models/Inkling-2-Mini")
    pix, grid = v.preprocess(rgb)          # rgb: uint8 [h, w, 3] (or 4: RGBA)
    feats = v.forward(pix, grid)           # [rows * columns, 2304]
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from reclank.formats.safetensors import SafeTensors

TILE = 40


def _gelu(x):
    try:
        from scipy.special import erf
    except ImportError:          # (slow)
        erf = np.vectorize(math.erf, otypes=[np.float64])
    return (0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))).astype(np.float32)


def _ln(x, w, b, eps):
    m = x.mean(axis=-1, keepdims=True)
    d = x - m
    return d / np.sqrt((d * d).mean(axis=-1, keepdims=True) + eps) * w + b


def _softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


class InklingVision:
    def __init__(self, path):
        path = os.path.expanduser(path)
        vc = json.load(open(os.path.join(path, "config.json")))["vision_config"]
        self.H, self.L = vc["hidden_size"], vc["num_hidden_layers"]
        self.nh = vc["num_attention_heads"]
        self.hd = self.H // self.nh
        self.eps = vc.get("layer_norm_eps", 1e-5)
        self.patch, self.merge, self.side = vc.get("native_patch_size", 20), vc.get("adapter_merge_size", 2), \
            vc.get("posemb_grid_size", 32)
        self.theta = 10000.0
        self.st = SafeTensors(os.path.join(path, "model-00001-of-00001.safetensors"))
        self._w = {}

    def w(self, name):
        v = self._w.get(name)
        if v is None:
            v = self._w[name] = np.ascontiguousarray(self.st.get("model.visual." + name, dtype=np.float32))
        return v

    # ---- the processor

    @staticmethod
    def preprocess(img):
        """(pixel tiles [n, 40, 40, 3] float32, grid (1, rows, columns)) of an image: uint8 [h, w, 3] or RGBA."""
        a = np.asarray(img)
        if a.ndim == 2:
            a = np.repeat(a[:, :, None], 3, axis=2)
        if a.shape[2] == 4:
            h, w = a.shape[:2]
            bg = np.where(((np.arange(h)[:, None] // 8) + (np.arange(w)[None, :] // 8)) % 2 == 0, 204, 153)
            al = a[:, :, 3:4].astype(np.int32)
            a = ((a[:, :, :3].astype(np.int32) * al + bg[:, :, None] * (255 - al) + 127) // 255).astype(np.uint8)
        h, w = a.shape[:2]
        rows, cols = -(-h // TILE), -(-w // TILE)
        x = np.full((rows * TILE, cols * TILE, 3), -1.0, np.float32)
        x[:h, :w] = a[:, :, :3].astype(np.float32)
        x = (x * np.float32(1 / 255) - 0.5) / 0.5
        tiles = x.reshape(rows, TILE, cols, TILE, 3).transpose(0, 2, 1, 3, 4).reshape(rows * cols, TILE, TILE, 3)
        return np.ascontiguousarray(tiles), (1, rows, cols)

    # ---- the tower

    def _taps(self, index, size):
        """vision_utils._interpolation_axis_taps_weights, bilinear, align_corners off, border."""
        src = (index.astype(np.float32) + 0.5) * self.side / size - 0.5
        fl = np.floor(src)
        raw = fl.astype(np.int64)[:, None] + np.arange(2)
        taps = np.clip(raw, 0, self.side - 1)
        wts = np.clip(1 - np.abs(src[:, None] - fl[:, None] - np.arange(2)), 0, None)
        return taps, wts.astype(np.float32)

    def _block_rc(self, rows, cols):
        """The patch (row, column) of each patch in the order of the 2 x 2 blocks (a token's 4 in a row)."""
        m = self.merge
        n = rows * cols
        within = np.arange(n)
        bw = cols // m
        in_col, in_row = within % m, (within // m) % m
        block_col, block_row = (within // (m * m)) % bw, within // (m * m * bw)
        return block_row * m + in_row, block_col * m + in_col

    def _pos_embed(self, rows, cols):
        r, c = self._block_rc(rows, cols)
        ht, hw = self._taps(r, rows)
        wt, ww = self._taps(c, cols)
        idx = (ht[:, :, None] * self.side + wt[:, None, :]).reshape(-1, 4)
        wts = (hw[:, :, None] * ww[:, None, :]).reshape(-1, 4)
        tab = self.w("backbone.embeddings.position_embedding")
        return (tab[idx] * wts[:, :, None]).sum(1)

    def _rope(self, r, c):
        """(cos, sin) [n, hd] of the axial rope (rows r, columns c; 0 the class token)."""
        sd = self.hd // 2
        inv = 1.0 / (self.theta ** (np.arange(0, sd, 2, dtype=np.float32) / sd))
        fr = r[:, None].astype(np.float32) * inv[None]
        fc = c[:, None].astype(np.float32) * inv[None]
        ang = np.repeat(np.concatenate([fc, fr], axis=1), 2, axis=1)
        return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)

    @staticmethod
    def _rot(x, cos, sin):
        x2 = x.reshape(*x.shape[:-1], -1, 2)
        rp = np.stack([-x2[..., 1], x2[..., 0]], axis=-1).reshape(x.shape)
        return x * cos + rp * sin

    def forward(self, pix, grid):
        """The features [tokens, 2304] of one image's tiles (preprocess)."""
        _t, rows, cols = grid
        m, p = self.merge, self.patch
        pr, pc = rows * m, cols * m
        patches = pix.reshape(-1, m, p, m, p, 3).transpose(0, 1, 3, 2, 4, 5).reshape(-1, 3 * p * p)
        x = patches @ self.w("backbone.embeddings.patch_embedding.weight").T
        x = x + self._pos_embed(pr, pc)
        cls = (self.w("backbone.embeddings.class_embedding") + self.w("backbone.embeddings.cls_position_embedding"))
        h = np.concatenate([cls[None], x], axis=0).astype(np.float32)
        h = _ln(h, self.w("backbone.ln_pre.weight"), self.w("backbone.ln_pre.bias"), self.eps)
        r, c = self._block_rc(pr, pc)
        cos, sin = self._rope(np.concatenate([[0], r + 1]), np.concatenate([[0], c + 1]))
        n = h.shape[0]
        for i in range(self.L):
            b = "backbone.layers.%d." % i
            a = _ln(h, self.w(b + "ln_1.weight"), self.w(b + "ln_1.bias"), self.eps)
            q, k, v = ((a @ self.w(b + "self_attn.%s_proj.weight" % x_).T + self.w(b + "self_attn.%s_proj.bias" % x_))
                       .reshape(n, self.nh, self.hd) for x_ in ("q", "k", "v"))
            q = self._rot(q, cos[:, None], sin[:, None])
            k = self._rot(k, cos[:, None], sin[:, None])
            qh, kh, vh = (np.ascontiguousarray(y.transpose(1, 0, 2)) for y in (q, k, v))      # [nh, n, hd]
            sc = np.matmul(qh, kh.transpose(0, 2, 1)) / math.sqrt(self.hd)
            o = np.matmul(_softmax(sc), vh).transpose(1, 0, 2).reshape(n, self.H)
            o = o @ self.w(b + "self_attn.out_proj.weight").T + self.w(b + "self_attn.out_proj.bias")
            h = h + self.w(b + "ls_1.gamma") * o
            a = _ln(h, self.w(b + "ln_2.weight"), self.w(b + "ln_2.bias"), self.eps)
            f = _gelu(a @ self.w(b + "mlp.c_fc.weight").T + self.w(b + "mlp.c_fc.bias"))
            f = f @ self.w(b + "mlp.c_proj.weight").T + self.w(b + "mlp.c_proj.bias")
            h = h + self.w(b + "ls_2.gamma") * f
        pt = h[1:].reshape(-1, m * m * self.H)
        z = _gelu(pt @ self.w("proj_in.weight").T)
        return (z @ self.w("proj_out.weight").T).astype(np.float32)


def _bf16_bits(a):
    """float32 values widened from bfloat16 (the checkpoint's) back to their bits (exact)."""
    a = np.ascontiguousarray(a, np.float32)
    return (a.view(np.uint32) >> 16).astype(np.uint16)


class InklingVisionGPU(InklingVision):
    """InklingVision on the GPU: the tower as one program of the encoder records (reclank/encoders/runtime.py:
    ENC_LINEAR of the matrices in BF12 (to_bf12_dev: the bfloat16 values in 12.25 bits; the patch embedding's
    1200 columns are no multiple of 32, so bfloat16) on the tensor cores, ENC_LNORM, ENC_ROPE_TAB (the
    interleaved pairs at each row's angles), ENC_ATTN, ENC_GELU (erf), ENC_MUL_VEC (the layer scales)), the
    merger a second one. The host makes the patches, the position rows (the class token's first) and the rope's
    tables. gpu False: the same programs in C on the CPU.

        v = InklingVisionGPU("~/models/Inkling-2-Mini")
        pix, grid = v.preprocess(rgb)
        feats = v.forward(pix, grid)           # [rows * columns, 2304]
    """

    def __init__(self, path, gpu=True):
        super().__init__(path)
        from reclank.encoders.runtime import _Runner, to_bf12_dev
        from reclank.models.qwen.vision import _Lin
        self.gpu = bool(gpu)
        W = self.w

        def lin(name, bias=True):
            wb = _bf16_bits(W(name + ".weight"))
            return _Lin(wb, W(name + ".bias") if bias else None)
        self.lin_patch = _Lin(_bf16_bits(W("backbone.embeddings.patch_embedding.weight")), None)
        self.blk = []
        for i in range(self.L):
            b = "backbone.layers.%d." % i
            self.blk.append(dict(
                n1=(W(b + "ln_1.weight"), W(b + "ln_1.bias")), n2=(W(b + "ln_2.weight"), W(b + "ln_2.bias")),
                q=lin(b + "self_attn.q_proj"), k=lin(b + "self_attn.k_proj"), v=lin(b + "self_attn.v_proj"),
                o=lin(b + "self_attn.out_proj"), fc1=lin(b + "mlp.c_fc"), fc2=lin(b + "mlp.c_proj"),
                ls1=W(b + "ls_1.gamma"), ls2=W(b + "ls_2.gamma")))
        self.ln_pre = (W("backbone.ln_pre.weight"), W("backbone.ln_pre.bias"))
        self.lin_in, self.lin_out = lin("proj_in", False), lin("proj_out", False)
        self.inter = self.blk[0]["fc1"].w.shape[0]
        self.kp = self.lin_patch.w.shape[1]
        self.scale = np.full(self.H, 1.0 / math.sqrt(self.hd), np.float32)
        self.bf12 = 0
        if self.gpu:
            for ln in [self.lin_patch, self.lin_in, self.lin_out] + [b[k] for b in self.blk
                                                                    for k in ("q", "k", "v", "o", "fc1", "fc2")]:
                self.bf12 += bool(to_bf12_dev(ln, True))
        # (the float32 copies of the matrices: not needed any more)
        self._w = {k: v for k, v in self._w.items() if v.ndim == 1 or "position_embedding" in k}
        self.vit = _Runner(self._vit_program, keep_gpu=1)
        self.merge_run = _Runner(self._merge_program, keep_gpu=1)

    def _vit_program(self, n, gpu=True):
        """The tower of n rows (the class token, then the patches): inputs "p" [n, 1200] (zeros in row 0), "x0"
        [n, 1024] (the class token's row, the patches' position rows), "cos", "sin" [n, 32]; output "x"."""
        from reclank.encoders.runtime import _EncCompiler
        w, H, hd, inter, kp = self.H, self.nh, self.hd, self.inter, self.kp
        c = _EncCompiler(self.eps, pack=not gpu, rows=n, kmax=max(kp, w, inter))
        z = lambda *shape: np.zeros(shape, np.float32)  # noqa: E731
        c.env.update(p=z(n, kp), x0=z(n, w), x=z(n, w), h=z(n, w), q=z(n, w), k=z(n, w), v=z(n, w), o=z(n, w),
                     t=z(n, w), g=z(n, inter), cos=z(n, hd // 2), sin=z(n, hd // 2),
                     _scratch=np.zeros(n * max(kp, w, inter), np.float32))
        forms = [("set", "x", ("enc_linear", self.lin_patch, "p")), ("enc_add", "x", "x0"),
                 ("set", "x", ("enc_lnorm", "x", self.ln_pre[0], self.ln_pre[1], w))]
        for b in self.blk:
            forms += [
                ("set", "h", ("enc_lnorm", "x", b["n1"][0], b["n1"][1], w)),
                ("set", "q", ("enc_linear", b["q"], "h")),
                ("set", "k", ("enc_linear", b["k"], "h")),
                ("set", "v", ("enc_linear", b["v"], "h")),
                ("enc_rope_tab", "q", "cos", "sin", H, hd),
                ("enc_rope_tab", "k", "cos", "sin", H, hd),
                ("set", "q", ("enc_mul_vec", "q", self.scale)),
                ("set", "o", ("enc_attn", "q", "k", "v", H, hd)),
                ("set", "t", ("enc_linear", b["o"], "o")),
                ("set", "t", ("enc_mul_vec", "t", b["ls1"])),
                ("enc_add", "x", "t"),
                ("set", "h", ("enc_lnorm", "x", b["n2"][0], b["n2"][1], w)),
                ("set", "g", ("enc_linear", b["fc1"], "h")),
                ("set", "g", ("enc_gelu", "g", True)),
                ("set", "t", ("enc_linear", b["fc2"], "g")),
                ("set", "t", ("enc_mul_vec", "t", b["ls2"])),
                ("enc_add", "x", "t"),
            ]
        c.compile(("seq", *forms))
        return c.p.finish()

    def _merge_program(self, m, gpu=True):
        """The merger of m tokens: input "b" [m, 4096] (each token's 4 patch rows); output "y" [m, 2304]."""
        from reclank.encoders.runtime import _EncCompiler, _shape
        kb, mid = _shape(self.lin_in)[1], _shape(self.lin_in)[0]
        dim = _shape(self.lin_out)[0]
        c = _EncCompiler(self.eps, pack=not gpu, rows=m, kmax=max(kb, mid))
        z = lambda *shape: np.zeros(shape, np.float32)  # noqa: E731
        c.env.update(b=z(m, kb), a=z(m, mid), y=z(m, dim), _scratch=np.zeros(m * max(kb, mid), np.float32))
        c.compile(("seq", ("set", "a", ("enc_linear", self.lin_in, "b")), ("set", "a", ("enc_gelu", "a", True)),
                   ("set", "y", ("enc_linear", self.lin_out, "a"))))
        return c.p.finish()

    def forward(self, pix, grid):
        """The features [tokens, 2304] of one image's tiles (preprocess)."""
        _t, rows, cols = grid
        m, p = self.merge, self.patch
        pr, pc = rows * m, cols * m
        patches = pix.reshape(-1, m, p, m, p, 3).transpose(0, 1, 3, 2, 4, 5).reshape(-1, 3 * p * p)
        n = patches.shape[0] + 1
        pin = np.zeros((n, self.kp), np.float32)
        pin[1:] = patches
        x0 = np.empty((n, self.H), np.float32)
        x0[0] = self.w("backbone.embeddings.class_embedding") + self.w("backbone.embeddings.cls_position_embedding")
        x0[1:] = self._pos_embed(pr, pc)
        r, c = self._block_rc(pr, pc)
        rr, cc = np.concatenate([[0], r + 1]), np.concatenate([[0], c + 1])
        sd = self.hd // 2
        inv = 1.0 / (self.theta ** (np.arange(0, sd, 2, dtype=np.float32) / sd))
        ang = np.concatenate([cc[:, None].astype(np.float32) * inv[None], rr[:, None].astype(np.float32) * inv[None]],
                             axis=1)
        cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        x = self.vit.run(n, self.gpu, {"p": pin, "x0": x0, "cos": cos, "sin": sin}, "x")
        b = np.ascontiguousarray(x[1:].reshape(-1, m * m * self.H))
        return self.merge_run.run(b.shape[0], self.gpu, {"b": b}, "y")

    def release(self):
        """Free the GPU memory of the programs and the weights (the next image uploads them again)."""
        self.vit.release()
        self.merge_run.release()

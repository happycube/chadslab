"""Inkling 2 Mini (thinkingmachines/Inkling-2-Mini; docs/INKLING2_PLAN.md phase 2): the GGUF view
of the checkpoint (as nvfp4_st.NVFP4Source: tensors {name: (dims in the ggml order, type, 0)},
raw(name), dequant(name, rows)).

The names of the file are model.llm.* (conversion_mapping.py of transformers PR 51050 has the
HF ones). What each becomes:
- **The routed experts.** Each layer's w13 [128, 2304, ...] has its rows interleaving gate (even)
  and up (odd); they become two stacks, ffn_gate_exps and ffn_up_exps, and w2 becomes
  ffn_down_exps:
  - layers 0-19, NVFP4: KQ_NVX (groups of 16 rows: the codes, the E4M3 scales, the float32
    scale of the matrix, which is the expert's amax / outer_scale_denominator; lossless);
  - layers 20-23, MXFP8: KQ_MXF8 rows (the E4M3 codes, the E8M0 scale of each 32; lossless).
- **The BF16 matrices read per token** (the attention's q, gate, o, k, v, the relative states,
  the sink; the message gates; the unembed's first 200058 rows): BF12 (type 57). rep has
  kq_bf16_to_bf12's report of each (zeroed, collisions, largest, ...). RECLANK_INK_BF12=0 keeps
  them KQ_BF16.
- **The embedding:** BF16 rows (read by row).
- **The rest as float32:** the router (HF computes it in float32) and its bias, the norms, the
  clip scales, the relative proj, the convolutions, the attention-residual queries, and the
  message queries merged to [12 loop layers, (q, k, v, mlp), 2304]
  (Inkling2LoopMergeMessageQueries).

With drafter=True the drafter's tensors too (mtp.safetensors: dspark.*, _build_drafter). Not here yet: the
vision tower (phase 7).
"""
from __future__ import annotations

import json
import os

import numpy as np

from reclank.backends.cpu import cops
from reclank.formats.fp4local_st import mxf8_pack, mxf8_row_bytes
from reclank.formats.safetensors import SafeTensors

KQ_F32, KQ_BF16, KQ_NVX, KQ_BF12, KQ_MXF8 = 0, 30, 53, 57, 66
FILE = "model-00001-of-00001.safetensors"


def bf12_row_bytes(cols):
    """A BF12 row (formats/gguf.py BF12): a byte a value, 4 bits a value, a byte for each 32, zeros
    to 16 bytes."""
    return (cols + cols // 2 + cols // 32 + 15) // 16 * 16


def row_bytes(type_, cols):
    return {KQ_F32: 4 * cols, KQ_BF16: 2 * cols, KQ_NVX: cops.kq_nvx_row_bytes(cols),
            KQ_MXF8: mxf8_row_bytes(cols), KQ_BF12: bf12_row_bytes(cols)}[type_]


class Inkling2Source:
    """The GGUF view of the checkpoint (see the module text)."""

    def __init__(self, path, drafter=False):
        """drafter: the tensors of mtp.safetensors too (the dspark.* names; models/inkling2/dspark.py)."""
        self.path = os.path.expanduser(path)
        self.drafter = drafter
        cfg = json.load(open(os.path.join(self.path, "config.json")))
        self.hf = cfg["text_config"]
        self.st = SafeTensors(os.path.join(self.path, FILE))
        self.L = self.hf["num_hidden_layers"]
        self.E = self.hf["n_routed_experts"]
        self.H = self.hf["hidden_size"]
        self.vocab = self.hf["unpadded_vocab_size"]
        lc = self.hf["loop_config"]
        self.loop0, self.loop1 = lc["core_start"], lc["core_end"]
        self.full = [(i + 1) % 6 == 0 for i in range(self.L)]
        self.bf12 = os.environ.get("RECLANK_INK_BF12", "1") != "0"
        self.meta = {"general.architecture": "inkling2_loop"}
        self.tensors = {}
        self._map = {}
        self._cache = {}
        self.rep = {}
        self.mtp = SafeTensors(os.path.join(self.path, "mtp.safetensors")) if drafter else None
        self._build()
        if drafter:
            self._build_drafter()

    # ---- the map

    def _add(self, gname, kind, src, dims, type_):
        self._map[gname] = (kind, src)
        self.tensors[gname] = (tuple(dims), type_, 0)

    def _shape(self, name):
        return tuple(self.st.shape("model.llm." + name))

    def _mat(self, gname, hf, rows=None):
        r, c = self._shape(hf)
        self._add(gname, "mat", (hf, rows or r), (c, rows or r), KQ_BF12 if self.bf12 else KQ_BF16)

    def _f32(self, gname, hf):
        self._add(gname, "f32", hf, tuple(reversed(self._shape(hf))), KQ_F32)

    def _build(self):
        self._add("token_embd.weight", "bf16", "embed.weight", tuple(reversed(self._shape("embed.weight"))), KQ_BF16)
        self._f32("token_embd_norm.weight", "embed_norm.weight")
        self._mat("output.weight", "unembed.weight", rows=self.vocab)
        self._f32("output_norm.weight", "norm.weight")
        self._f32("output_res_q.weight", "attn_res.output_query")
        n_loop = self.loop1 - self.loop0
        self._add("loop_msg_q.weight", "msgq", None, (self.H, 4, n_loop), KQ_F32)
        for i in range(self.L):
            b, p = "blk.%d." % i, "layers.%d." % i
            a = p + "attn."
            for x, g in (("wq_du", "attn_q"), ("gate_attn", "attn_gate"), ("wo_ud", "attn_output"),
                         ("wk_dv", "attn_k"), ("wv_dv", "attn_v"), ("wr_du", "attn_rel"),
                         ("attn_sink_proj", "attn_sink")):
                self._mat(b + g + ".weight", a + x + ".weight")
            self._f32(b + "attn_q_scale.weight", a + "q_l2_clip.scale")
            self._f32(b + "attn_rel_scale.weight", a + "rel_l2_clip.scale")
            self._f32(b + "attn_rel_proj.weight", a + "rel_logits_proj.proj")
            if self.full[i]:
                for x in ("k", "v"):
                    self._f32(b + "attn_%s_conv_static.weight" % x, a + "%s_sconv.static_w" % x)
                    self._f32(b + "attn_%s_conv_proj.weight" % x, a + "%s_sconv.weight_proj" % x)
                for x in ("q", "k", "v"):
                    self._f32(b + "attn_%s_in_norm.weight" % x, p + "%s_input_norm.weight" % x)
            else:
                self._f32(b + "attn_k_conv.weight", a + "k_sconv.weight")
                self._f32(b + "attn_v_conv.weight", a + "v_sconv.weight")
                self._f32(b + "attn_norm.weight", p + "attn_norm.weight")
            self._f32(b + "attn_post_conv.weight", p + "attn_sconv.weight")
            self._f32(b + "ffn_post_conv.weight", p + "mlp_sconv.weight")
            self._f32(b + "ffn_norm.weight", p + "mlp_norm.weight")
            if i > 0:
                self._f32(b + "attn_res_q.weight", "attn_res.attn_queries.%d" % (i - 1))
            self._f32(b + "ffn_res_q.weight", "attn_res.mlp_queries.%d" % i)
            self._f32(b + "ffn_gate_inp.weight", p + "mlp.gate.weight")
            self._f32(b + "exp_probs_b.bias", p + "mlp.gate.bias")
            if self.loop0 <= i < self.loop1:
                for c, g in (("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "ffn")):
                    for w in ("down", "forget", "gain"):
                        self._mat(b + "msg_%s_%s.weight" % (g, w), p + "controllers.%s.%s_weight" % (c, w))
            nv = "model.llm." + p + "mlp.experts.w13_weight_amax" in self.st.header
            for x, src, half in (("gate", "w13", 0), ("up", "w13", 1), ("down", "w2", None)):
                shp = self._shape(p + "mlp.experts.%s_weight" % src)        # [E, rows, cols (/ 2)]
                rows = shp[1] // 2 if half is not None else shp[1]
                cols = shp[2] * 2 if nv else shp[2]
                self._add(b + "ffn_%s_exps.weight" % x, "nvx" if nv else "mxf8", (p, src, half),
                          (cols, rows, self.E), KQ_NVX if nv else KQ_MXF8)

    def _build_drafter(self):
        """The drafter's tensors (mtp.safetensors): its BF16 matrices BF12 (as the model's), the norms float32,
        markov_w1 float32 (the rows DS_GATHER reads), fold = unembed hidden_out (BF12, made once in float64 as
        SGLang's Inkling2MTPHead.attach_fold, rounded to BF16) and fold_b (float32)."""
        mc = json.load(open(os.path.join(self.path, "config.json")))["mtp_config"]
        L = mc["num_hidden_layers"]
        sh = lambda n: tuple(self.mtp.shape(n))  # noqa: E731
        for i in range(L):
            p, b = "layers.%d." % i, "dspark.blk.%d." % i
            for x, g in (("self_attn.q_proj", "attn_q"), ("self_attn.k_proj", "attn_k"), ("self_attn.v_proj", "attn_v"),
                         ("self_attn.o_proj", "attn_output"), ("self_attn.k_proj_ctx", "ctx_k"),
                         ("self_attn.v_proj_ctx", "ctx_v"), ("mlp.gate_proj", "ffn_gate"), ("mlp.up_proj", "ffn_up"),
                         ("mlp.down_proj", "ffn_down")):
                r, c = sh(p + x + ".weight")
                self._add(b + g + ".weight", "mtpmat", p + x + ".weight", (c, r), KQ_BF12 if self.bf12 else KQ_BF16)
            for x, g in (("input_layernorm", "attn_norm"), ("post_attention_layernorm", "ffn_norm"),
                         ("self_attn.q_norm", "attn_q_norm"), ("self_attn.k_norm", "attn_k_norm"),
                         ("self_attn.k_norm_ctx", "ctx_k_norm"), ("dflare_norm", "dflare_norm")):
                self._add(b + g + ".weight", "mtpf32", p + x + ".weight", tuple(reversed(sh(p + x + ".weight"))), KQ_F32)
        for x, g in (("norm.weight", "output_norm.weight"), ("mask_embed", "mask_embed"), ("fuse_weight", "fuse_weight"),
                     ("markov_head.dflare_norm.weight", "markov_dflare_norm.weight"),
                     ("markov_head.rnn_proj.bias", "markov_rnn.bias"), ("markov_head.markov_w1.weight", "markov_w1.weight")):
            self._add("dspark." + g, "mtpf32", x, tuple(reversed(sh(x))), KQ_F32)
        r, c = sh("markov_head.rnn_proj.weight")
        self._add("dspark.markov_rnn.weight", "mtpmat", "markov_head.rnn_proj.weight", (c, r),
                  KQ_BF12 if self.bf12 else KQ_BF16)
        rank = sh("markov_head.hidden_out.weight")[1]
        self._add("dspark.markov_fold.weight", "fold", None, (rank, self.vocab), KQ_BF12 if self.bf12 else KQ_BF16)
        self._add("dspark.markov_fold.bias", "foldb", None, (self.vocab,), KQ_F32)

    def _fold(self):
        """(fold [vocab, rank] float64, fold_b [vocab]) of unembed and hidden_out (made once)."""
        f = self._cache.get("_fold")
        if f is None:
            u = self.st.get_rows("model.llm.unembed.weight", 0, self.vocab, dtype=np.float32).astype(np.float64)
            w = self.mtp.get("markov_head.hidden_out.weight").astype(np.float64)
            b = self.mtp.get("markov_head.hidden_out.bias").astype(np.float64)
            f = self._cache["_fold"] = (u @ w, u @ b)
        return f

    # ---- the data

    def _get(self, name, dtype=np.float32):
        return self.st.get("model.llm." + name, dtype=dtype)

    def _make(self, gname):
        kind, src = self._map[gname]
        if kind == "f32":
            return np.ascontiguousarray(self._get(src), dtype=np.float32)
        if kind == "bf16":
            return self.st.get_bf16("model.llm." + src)
        if kind == "mtpf32":
            return np.ascontiguousarray(self.mtp.get(src, dtype=np.float32))
        if kind in ("mtpmat", "fold"):
            if kind == "mtpmat":
                bits = np.ascontiguousarray(self.mtp.get_bf16(src))
            else:
                f = self._fold()[0].astype(np.float32)
                bits = ((f.view(np.uint32) + (np.uint32(0x7FFF) + ((f.view(np.uint32) >> 16) & 1))) >> 16).astype(np.uint16)
            if not self.bf12:
                return bits
            data, rep = cops.kq_bf16_to_bf12(bits, bits.shape[1])
            self.rep[gname] = rep
            return np.ascontiguousarray(data).reshape(-1)
        if kind == "foldb":
            return np.ascontiguousarray(self._fold()[1].astype(np.float32))
        if kind == "msgq":
            n_loop = self.loop1 - self.loop0
            q = self._get("middle_cycle_cross_pass_queries").reshape(n_loop, 2, self.H)
            kv = self._get("middle_cycle_cross_pass_kv_queries").reshape(n_loop, 2, self.H)
            return np.ascontiguousarray(np.concatenate([q[:, :1], kv, q[:, 1:]], axis=1), np.float32)
        if kind == "mat":
            hf, rows = src
            bits = np.ascontiguousarray(self.st.get_bf16("model.llm." + hf)[:rows])
            if not self.bf12:
                return bits
            data, rep = cops.kq_bf16_to_bf12(bits, bits.shape[1])
            self.rep[gname] = rep
            return np.ascontiguousarray(data).reshape(-1)
        if kind in ("nvx", "mxf8"):
            p, srcn, half = src
            e_p = "model.llm." + p + "mlp.experts."
            cols, rows, E = self.tensors[gname][0]
            from reclank.runtime import numa
            w_all = self.st.get_rows(e_p + srcn + "_weight", 0, E, dtype=None)
            s_all = self.st.get_rows(e_p + srcn + "_weight_scale", 0, E, dtype=None)
            if kind == "nvx":
                amax = self._get(p + "mlp.experts.%s_weight_amax" % srcn)
                den = np.float32(self._get(p + "mlp.experts.%s_weight_outer_scale_denominator" % srcn)[0])
                stride = 1 if half is None else 2
                r0 = 0 if half is None else half
                ws = [w_all[e, r0:] for e in range(E)]
                ss = [s_all[e, r0:] for e in range(E)]
                gs = (amax[:E].astype(np.float32) / den)
                out = numa.empty_on(E * rows * cops.kq_nvx_row_bytes(cols), np.uint8, 0)
                cops.kq_nvx_pack(ws, ss, gs, rows, cols, out, row_stride=stride)
                return out
            sel = slice(None) if half is None else slice(half, None, 2)
            rb = mxf8_row_bytes(cols)
            out = numa.empty_on((E, rows, rb), np.uint8, 0)
            out[:, :, :cols] = w_all[:, sel, :]
            out[:, :, cols:cols + cols // 32] = s_all[:, sel, :]
            if rb > cols + cols // 32:
                out[:, :, cols + cols // 32:] = 0
            return out.reshape(-1)
        raise KeyError(gname)

    def raw(self, gname):
        """(the data, dims in the ggml order, the type), as GGUF.raw."""
        a = self._cache.get(gname)
        if a is None:
            a = self._cache[gname] = self._make(gname)
        dims, type_, _ = self.tensors[gname]
        return a, dims, type_

    def drop(self, gname):
        """Forget the made data of a tensor (its bytes went to the GPU)."""
        self._cache.pop(gname, None)

    def dequant(self, gname, rows=None):
        """float32 values in the NumPy shape (rows selects the first index), as GGUF.dequant."""
        dims, type_, _ = self.tensors[gname]
        shape = tuple(reversed(dims))
        a, _dims, _t = self.raw(gname)
        if type_ == KQ_F32:
            a = a.reshape(shape)
            return a if rows is None else a[np.asarray(rows)]
        cols = dims[0]
        mat = np.ascontiguousarray(a).reshape(-1).view(np.uint8)
        per = int(np.prod(shape[1:-1])) if len(shape) > 2 else 1
        idx = np.arange(shape[0]) if rows is None else np.asarray(rows).reshape(-1)
        ids = (idx[:, None] * per + np.arange(per)[None, :]).reshape(-1)
        out = cops.kq_rows(mat, type_, cols, ids)
        return out.reshape((len(idx),) + shape[1:])

    def close(self):
        self.st.close()

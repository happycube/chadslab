"""Read GGUF files with NumPy only.

The block formats ported from ggml (ggml/src/ggml-common.h,
ggml/src/ggml-quants.c; MIT License; Copyright (c) 2023-2026 The ggml authors).
See THIRD_PARTY_NOTICES.md.

The GGUF format holds quantized blocks. This module does four tasks:

1. Read the metadata and the tensor directory.
2. Dequantize one tensor on demand to float32.
3. Map the GGUF tensor names to the names of this runtime.
4. Give the Q4_0 tensors in the runtime int4 layout.

The reader maps the file into memory. It reads the small block headers as
needed. It does not copy the whole tensor.

Only the quant types of the Gemma 4 QAT files are implemented: F32, F16, BF16,
Q4_0, and Q6_K. A different type raises an error.
"""
from __future__ import annotations

import mmap
import os
import re
import struct
import types

import numpy as np

from reclank.core import ops
from reclank.core.ops import to_bf16

# The GGML data types.
F32, F16, Q4_0, Q4_1 = 0, 1, 2, 3
Q5_0, Q5_1, Q8_0, Q8_1 = 6, 7, 8, 9
Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K = 10, 11, 12, 13, 14, 15
IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S = 16, 17, 18, 19
IQ4_NL = 20
IQ3_S, IQ2_S = 21, 22
IQ4_XS = 23
IQ1_M = 29
BF16 = 30
# The types of this runtime (not of ggml), in files of
# scripts/convert_nvfp4_gguf.py: NVFP4 in the rows of KQ_NV4 (backends/cpu/csrc/kernels/kq:
# the codes, the scales, the float32 scale of the matrix, zeros to 16 bytes),
# NVFP4 in groups of 16 rows (KQ_NVX; 16 "rows" of cols / 32 * 18 + 1 bytes
# are a group), and rows of FP8 E4M3 codes (one byte for each value; the
# tensor <name>.scale holds the scale).
NV4 = 51
E4M3_ROWS = 52
NVX = 53
# RQ8_0 (scripts/convert_q8_gguf.py --experts rq8, RQ8_EXPERTS_PLAN.md): the
# blocks of Q8_0, of the values of a row after the TQ6 rotation of each 32
# (reclank/formats/tq6.py rotate: the signs TQ6_SIGNS, WHT32 with the butterflies of
# stride 1 first, / sqrt(32)). w.x = (R w).(R x): the Q8_0 kernels run on the
# rotated x. The file holds the rotation (ROTATION_META); the reader checks it.
RQ8_0 = 55
# RQ6_K (RQ6_MIX_PLAN.md): the blocks of Q6_K (256 values, 210 bytes) of the
# rotated rows, the rotation of RQ8_0.
RQ6_K = 56
# RQ4_K, RQ5_K (QWEN_DENSE_QUANT.md): the blocks of Q4_K, Q5_K of the rotated
# rows, the rotation of RQ8_0.
RQ4_K = 58
RQ5_K = 59
# the rotated types and the type of their blocks
ROT_BASE = {RQ8_0: 8, RQ6_K: 14, RQ4_K: 12, RQ5_K: 13}
# BF12 (plan-scripts/BF12_PLAN.md): the bfloat16 values of a row in 12.25
# bits, exact but for the values more than 15 binades under the largest of
# their group of 32 (they decode to 0): in each group of 32 the sign and the
# mantissa of each value (a byte), the gap of its exponent to the largest of
# the group (4 bits), and that largest exponent (a byte); the row padded to
# 16 bytes. Sign 1, gap 15, mantissa 0 is the zero code. cops.kq_bf16_to_bf12.
BF12 = 57
# F20 (backends/cpu/csrc/kernels/kq/formats.c KQ_F20): float32 values to 16 significant bits
# (to nearest, even) in BF12's groups of 32: a uint16 of the sign and 15 bits of the mantissa a
# value, its exponent gap (4 bits) and the group's largest exponent (a byte), 20.25 bits a value;
# zero more than 15 binades under the largest of the group. cops.kq_f32_to_f20.
F20 = 68
# MXF8 (FP4-Local, docs/FP4LOCAL_PLAN.md): an MXFP8 row, its E4M3 codes, then an E8M0 scale for
# each 32 (e4m3 2^(s - 127)), zeros to 16 bytes (backends/cpu/csrc/kernels/kq KQ_MXF8)
MXF8 = 66
# Q4X (KQ_Q4X of backends/cpu/csrc/kernels/kq/formats.c): Q4_0 in groups of 16 rows, the same 18 bytes
# for each 32 values; for each block of 32 columns of a group 288 bytes (the codes of the 16 rows in 8
# steps, then their float16 scales). Not in a file: the weightkeeper holds the Q4_0 matrices of a Gemma 4
# file so (reclank/models/qwen/keep.py layout_gguf), the only copy of them in memory.
Q4X = 54
# ggml's F8_E4M3 (llama.cpp PR 32517: Hy4-flash's Engram table): one OCP E4M3 code a value, no scale
F8_E4M3 = 43
_ROW_BYTES = {F8_E4M3: lambda cols: cols,
              NV4: lambda cols: (cols // 2 + cols // 16 + 4 + 15) // 16 * 16,
              MXF8: lambda cols: (cols + cols // 32 + 15) // 16 * 16,
              E4M3_ROWS: lambda cols: cols,
              NVX: lambda cols: cols // 32 * 18 + 1,
              BF12: lambda cols: (cols + cols // 2 + cols // 32 + 15) // 16 * 16,
              F20: lambda cols: (2 * cols + cols // 2 + cols // 32 + 15) // 16 * 16}


def _e4m3_values():
    b = np.arange(256)
    e, m = (b >> 3) & 15, b & 7
    v = np.where(e == 0, m / 512.0, (1 + m / 8) * 2.0 ** (e - 7))
    return np.where(b & 128, -v, v).astype(np.float32)


E4M3_VALUES = _e4m3_values()

# The 16 values of the 4-bit codes of IQ4_NL (ggml kvalues_iq4nl).
_IQ4_NL_VALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89,
                           113], dtype=np.float32)

# (values in one block, bytes in one block) for each type.
_BLOCK = {
    F32: (1, 4), F16: (1, 2), BF16: (1, 2),
    Q4_0: (32, 18), Q4_1: (32, 20), Q5_0: (32, 22), Q5_1: (32, 24),
    Q8_0: (32, 34), Q8_1: (32, 36), Q6_K: (256, 210), Q4_K: (256, 144), Q5_K: (256, 176),
    IQ4_NL: (32, 18), IQ4_XS: (256, 136), Q3_K: (256, 110), IQ3_S: (256, 110), IQ3_XXS: (256, 98), Q2_K: (256, 84), IQ2_XXS: (256, 66),
    IQ2_XS: (256, 74), IQ2_S: (256, 82), IQ1_S: (256, 50), IQ1_M: (256, 56), RQ8_0: (32, 34), RQ6_K: (256, 210),
    RQ4_K: (256, 144), RQ5_K: (256, 176), Q4X: (32, 18),
}
_TYPE_NAME = {
    F32: "F32", F16: "F16", BF16: "BF16", Q4_0: "Q4_0", Q4_1: "Q4_1",
    Q5_0: "Q5_0", Q5_1: "Q5_1", Q8_0: "Q8_0", Q8_1: "Q8_1", Q6_K: "Q6_K",
    Q4_K: "Q4_K", Q5_K: "Q5_K", Q3_K: "Q3_K", IQ4_NL: "IQ4_NL", IQ4_XS: "IQ4_XS", IQ3_S: "IQ3_S", IQ3_XXS: "IQ3_XXS", Q2_K: "Q2_K",
    IQ2_XXS: "IQ2_XXS", IQ2_XS: "IQ2_XS", IQ2_S: "IQ2_S", IQ1_S: "IQ1_S", IQ1_M: "IQ1_M", NV4: "NV4", NVX: "NVX", E4M3_ROWS: "E4M3_ROWS",
    F8_E4M3: "F8_E4M3", RQ8_0: "RQ8_0", RQ6_K: "RQ6_K", RQ4_K: "RQ4_K", RQ5_K: "RQ5_K", BF12: "BF12", F20: "F20", Q4X: "Q4X",
}

# The NumPy dtype of one block for the implemented types.
_BLOCK_DT = {
    F32: np.dtype("<f4"),
    F16: np.dtype("<f2"),
    BF16: np.dtype("<u2"),
    Q4_0: np.dtype([("d", "<f2"), ("qs", "u1", (16,))]),
    Q6_K: np.dtype([("ql", "u1", (128,)), ("qh", "u1", (64,)),
                    ("sc", "i1", (16,)), ("d", "<f2")]),
    Q8_0: np.dtype([("d", "<f2"), ("qs", "i1", (32,))]),
    RQ8_0: np.dtype([("d", "<f2"), ("qs", "i1", (32,))]),
    RQ6_K: np.dtype([("ql", "u1", (128,)), ("qh", "u1", (64,)),
                     ("sc", "i1", (16,)), ("d", "<f2")]),
    Q5_0: np.dtype([("d", "<f2"), ("qh", "<u4"), ("qs", "u1", (16,))]),
    Q5_1: np.dtype([("d", "<f2"), ("m", "<f2"), ("qh", "<u4"), ("qs", "u1", (16,))]),
    IQ4_NL: np.dtype([("d", "<f2"), ("qs", "u1", (16,))]),
    # ggml block_iq4_xs: d, the high 2 bits of the 8 scales, their low 4 bits
    # (2 in a byte), and the codes of 256 values.
    IQ4_XS: np.dtype([("d", "<f2"), ("sh", "<u2"), ("sl", "u1", (4,)), ("qs", "u1", (128,))]),
    Q4_K: np.dtype([("d", "<f2"), ("dmin", "<f2"), ("sc", "u1", (12,)), ("qs", "u1", (128,))]),
    # ggml block_q3_K: the high bit of each value (bit k of byte l: value 32 k + l), the low 2 bits
    # (bits 2 j of byte 32 h + l: value 128 h + 32 j + l), the 16 scales of 6 bits, d
    Q3_K: np.dtype([("hm", "u1", (32,)), ("qs", "u1", (64,)), ("sc", "u1", (12,)), ("d", "<f2")]),
    # ggml block_iq3_xxs and block_iq3_s (backends/include/iq_tables.h)
    IQ3_XXS: np.dtype([("d", "<f2"), ("qs", "u1", (64,)), ("ss", "<u4", (8,))]),
    # ggml block_q2_K: the scale (low 4 bits) and min (high 4 bits) of each 16, the 2-bit values (as Q3_K's
    # low bits), d, dmin
    Q2_K: np.dtype([("sc", "u1", (16,)), ("qs", "u1", (64,)), ("d", "<f2"), ("dmin", "<f2")]),
    IQ2_XXS: np.dtype([("b", "u1", (66,))]),            # (reclank/formats/iq2.py)
    # ggml block_iq2_xs, block_iq2_s, block_iq1_s, block_iq1_m (backends/include/iq_tables.h)
    IQ2_XS: np.dtype([("d", "<f2"), ("qs", "<u2", (32,)), ("sc", "u1", (8,))]),
    IQ2_S: np.dtype([("d", "<f2"), ("qs", "u1", (32,)), ("signs", "u1", (32,)), ("qh", "u1", (8,)),
                     ("sc", "u1", (8,))]),
    IQ1_S: np.dtype([("d", "<f2"), ("qs", "u1", (32,)), ("qh", "<u2", (8,))]),
    IQ1_M: np.dtype([("qs", "u1", (32,)), ("qh", "u1", (16,)), ("sc", "<u2", (4,))]),
    IQ3_S: np.dtype([("d", "<f2"), ("qs", "u1", (64,)), ("qh", "u1", (8,)), ("signs", "u1", (32,)),
                     ("sc", "u1", (4,))]),
    Q5_K: np.dtype([("d", "<f2"), ("dmin", "<f2"), ("sc", "u1", (12,)), ("qh", "u1", (32,)),
                    ("qs", "u1", (128,))]),
}
_BLOCK_DT[RQ4_K] = _BLOCK_DT[Q4_K]
_BLOCK_DT[RQ5_K] = _BLOCK_DT[Q5_K]
_BLOCK_DT[Q4X] = np.dtype([("b", "u1", (18,))])     # (the bytes of a group's rows: no block of its own)


_IQ3 = {}


def _iq_grid64(name, n):
    """The n uint64 entries of the grid name of backends/include/iq_tables.h as (n, 8) uint8 values."""
    if name not in _IQ3:
        h = os.path.join(os.path.dirname(os.path.dirname(__file__)), "backends", "include", "iq_tables.h")
        text = open(h).read()
        body = text[text.index("#define " + name):]
        body = body[:body.index("}")]
        w = np.array([int(x, 16) for x in re.findall(r"0x([0-9a-f]{16})ull", body)], np.uint64)
        assert w.size == n, (name, w.size)
        _IQ3[name] = w.view(np.uint8).reshape(n, 8)
    return _IQ3[name]


def _iq3_grid(name, n):
    """The n entries of the grid name of backends/include/iq_tables.h (the one copy) as (n, 4)
    uint8 values."""
    if name not in _IQ3:
        h = os.path.join(os.path.dirname(os.path.dirname(__file__)), "backends", "include", "iq_tables.h")
        text = open(h).read()
        body = text[text.index("#define " + name):]
        body = body[:body.index("}")]
        w = np.array([int(x, 16) for x in re.findall(r"0x([0-9a-f]{8})", body)], np.uint32)
        assert w.size == n, (name, w.size)
        _IQ3[name] = w.view(np.uint8).reshape(n, 4)
    return _IQ3[name]


def _k_scales(sc):
    """The 8 scales and 8 mins (6 bits each) of the 12 bytes of a Q4_K or
    Q5_K block, as get_scale_min_k4 of ggml does it. sc is (blocks, 12)."""
    sc = sc.astype(np.int32)
    s = np.empty((sc.shape[0], 8), np.int32)
    m = np.empty((sc.shape[0], 8), np.int32)
    s[:, :4] = sc[:, 0:4] & 63
    m[:, :4] = sc[:, 4:8] & 63
    s[:, 4:] = (sc[:, 8:12] & 0xF) | ((sc[:, 0:4] >> 6) << 4)
    m[:, 4:] = (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)
    return s, m

# The scalar metadata types of the GGUF format.
_NP_META = {
    0: np.uint8, 1: np.int8, 2: np.uint16, 3: np.int16, 4: np.uint32,
    5: np.int32, 6: np.float32, 7: np.uint8, 10: np.uint64, 11: np.int64,
    12: np.float64,
}
_SCALAR = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B",
    10: "<Q", 11: "<q", 12: "<d",
}
_STRING = 8
_ARRAY = 9
# Arrays with more elements than this keep a file offset instead of the values.
_KEEP = 4096

_PREFIX = "model.language_model."

# Map the name of one block tensor to the name of this runtime.
_BLOCK_NAMES = {
    "attn_norm.weight": "input_layernorm.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "ffn_norm.weight": "pre_feedforward_layernorm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "post_ffw_norm.weight": "post_feedforward_layernorm.weight",
    "post_ffw_norm_1.weight": "post_feedforward_layernorm_1.weight",
    "post_ffw_norm_2.weight": "post_feedforward_layernorm_2.weight",
    "pre_ffw_norm_2.weight": "pre_feedforward_layernorm_2.weight",
    "layer_output_scale.weight": "layer_scalar",
    # The per-layer embeddings of the E4B model.
    "inp_gate.weight": "per_layer_input_gate.weight",
    "proj.weight": "per_layer_projection.weight",
    "post_norm.weight": "post_per_layer_input_norm.weight",
    "ffn_gate_inp.weight": "router.proj.weight",
    "ffn_gate_inp.scale": "router.scale",
    "ffn_gate_up_exps.weight": "experts.gate_up_proj",
    "ffn_down_exps.weight": "experts.down_proj",
    "ffn_down_exps.scale": "router.per_expert_scale",
}
_GLOBAL_NAMES = {
    "token_embd.weight": "embed_tokens.weight",
    "output_norm.weight": "norm.weight",
    "rope_freqs.weight": "rope_freqs.weight",
    "per_layer_model_proj.weight": "per_layer_model_projection.weight",
    "per_layer_proj_norm.weight": "per_layer_projection_norm.weight",
    "per_layer_token_embd.weight": "embed_tokens_per_layer.weight",
}


def _read_string(f):
    """Read one string from the stream."""
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def _read_meta(f, t):
    """Read one metadata value from the stream."""
    if t in _SCALAR:
        return struct.unpack(_SCALAR[t], f.read(struct.calcsize(_SCALAR[t])))[0]
    if t == _STRING:
        return _read_string(f)
    if t == _ARRAY:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if et == _STRING:
            if n <= _KEEP:
                return [_read_string(f) for _ in range(n)]
            start = f.tell()
            for _ in range(n):
                _read_string(f)
            return {"__array__": n, "elem": et, "offset": start}
        dt = _NP_META.get(et)
        if dt is None:
            raise ValueError("metadata array element type %d" % et)
        itemsize = np.dtype(dt).itemsize
        raw = f.read(itemsize * n)
        return np.frombuffer(raw, dtype=dt).copy()
    raise ValueError("metadata type %d" % t)


def _dequant(raw, t, count):
    """Return float32 values from the blocks in raw.

    raw is a structured array of blocks. count is the number of values.
    """
    if t == F32:
        return np.asarray(raw, dtype=np.float32).reshape(-1)[:count]
    if t == F16:
        return raw.astype(np.float32).reshape(-1)[:count]
    if t == BF16:
        return (raw.astype(np.uint32) << 16).view(np.float32).reshape(-1)[:count]
    if t == Q4_0:
        # One byte holds value j in the low nibble and value j+16 in the high
        # nibble. The value is the nibble minus 8. The block has one scale.
        d = raw["d"].astype(np.float32)
        q = raw["qs"]
        lo = (q & 0x0F).astype(np.float32) - 8.0
        hi = (q >> 4).astype(np.float32) - 8.0
        out = np.concatenate([lo, hi], axis=1) * d[:, None]
        return out.reshape(-1)[:count]
    if t == Q5_0:
        # As Q5_1 with no offset: the 5-bit value minus 16, times d.
        q = raw["qs"]
        qh = raw["qh"].astype(np.uint32)[:, None]
        bits = np.arange(16, dtype=np.uint32)[None, :]
        lo = (q & 0x0F).astype(np.uint32) | (((qh >> bits) & 1) << 4)
        hi = (q >> 4).astype(np.uint32) | (((qh >> (bits + 16)) & 1) << 4)
        v = np.concatenate([lo, hi], axis=1).astype(np.float32) - 16.0
        return (v * raw["d"].astype(np.float32)[:, None]).reshape(-1)[:count]
    if t == Q5_1:
        # Value j (j < 16): the low 4 bits of byte j and bit j of qh; value
        # j + 16: the high 4 bits of byte j and bit j + 16 of qh. d q + m.
        q = raw["qs"]
        qh = raw["qh"].astype(np.uint32)[:, None]
        bits = np.arange(16, dtype=np.uint32)[None, :]
        lo = (q & 0x0F).astype(np.uint32) | (((qh >> bits) & 1) << 4)
        hi = (q >> 4).astype(np.uint32) | (((qh >> (bits + 16)) & 1) << 4)
        v = np.concatenate([lo, hi], axis=1).astype(np.float32)
        return (v * raw["d"].astype(np.float32)[:, None] +
                raw["m"].astype(np.float32)[:, None]).reshape(-1)[:count]
    if t == IQ4_NL:
        # 4-bit codes into a table of 16 values: the low 4 bits of byte j are
        # value j, the high 4 bits value j + 16.
        q = raw["qs"]
        v = np.concatenate([_IQ4_NL_VALUES[q & 0x0F], _IQ4_NL_VALUES[q >> 4]], axis=1)
        return (v * raw["d"].astype(np.float32)[:, None]).reshape(-1)[:count]
    if t == IQ4_XS:
        # 256 values in 8 parts of 32. Part j has the 6-bit scale ls (4 bits of
        # sl, 2 bits of sh) and the codes of 16 bytes as IQ4_NL: the low 4
        # bits of byte i are value i, the high 4 bits value i + 16. The value
        # is d (ls - 32) times the table value.
        nb = raw.shape[0]
        j = np.arange(8)
        sl = raw["sl"].astype(np.int32)[:, j // 2] >> (4 * (j % 2)) & 0xF
        sh = raw["sh"].astype(np.int32)[:, None] >> (2 * j) & 3
        ls = (sl | (sh << 4)) - 32                                  # (nb, 8)
        q = raw["qs"].reshape(nb, 8, 16)
        v = np.concatenate([_IQ4_NL_VALUES[q & 0x0F], _IQ4_NL_VALUES[q >> 4]], axis=2)
        out = v * (raw["d"].astype(np.float32)[:, None] * ls)[:, :, None]
        return out.astype(np.float32).reshape(-1)[:count]
    if t == Q3_K:
        # value v: the 2 bits (qs[32 (v // 128) + v % 32] >> 2 ((v % 128) // 32)) & 3, minus 4
        # where bit v // 32 of hm[v % 32] is 0; times d (sc - 32) of its 16 (sc: 4 bits of byte
        # i % 8, low half for i < 8, and 2 bits of byte 8 + i % 4 at 2 (i // 4))
        nb = raw.shape[0]
        v = np.arange(256)
        q = (raw["qs"][:, 32 * (v // 128) + v % 32] >> (2 * ((v % 128) // 32))) & 3
        h = (raw["hm"][:, v % 32] >> (v // 32)) & 1
        q = q.astype(np.int32) - 4 * (1 - h.astype(np.int32))
        i = np.arange(16)
        sc = raw["sc"].astype(np.int32)
        lo = (sc[:, i % 8] >> (4 * (i // 8))) & 0xF
        hi = (sc[:, 8 + i % 4] >> (2 * (i // 4))) & 3
        dl = raw["d"].astype(np.float32)[:, None] * ((lo | (hi << 4)) - 32).astype(np.float32)
        return (q.reshape(nb, 16, 16) * dl[:, :, None]).astype(np.float32).reshape(-1)[:count]
    if t == IQ3_S:
        # index i (64 a block): qs[i] and bit i % 8 of qh[i // 8]; its grid word gives values
        # 4 i .. 4 i + 3; value v negative where bit v % 8 of signs[v // 8] is set; times
        # d (1 + 2 s) of its 32 (s: 4 bits of sc[j // 2], low half for even j)
        nb = raw.shape[0]
        i = np.arange(64)
        idx = raw["qs"].astype(np.int32) | (((raw["qh"][:, i // 8] >> (i % 8)) & 1).astype(np.int32) << 8)
        g = _iq3_grid("IQ3S_GRID", 512)[idx].reshape(nb, 256).astype(np.float32)
        v = np.arange(256)
        sg = (raw["signs"][:, v // 8] >> (v % 8)) & 1
        j = np.arange(8)
        s = (raw["sc"][:, j // 2].astype(np.int32) >> (4 * (j % 2))) & 0xF
        db = raw["d"].astype(np.float32)[:, None] * (1 + 2 * s).astype(np.float32)
        out = np.where(sg == 1, -g, g).reshape(nb, 8, 32) * db[:, :, None]
        return out.astype(np.float32).reshape(-1)[:count]
    if t == Q2_K:
        # value v: (qs[32 (v // 128) + v % 32] >> 2 ((v % 128) // 32)) & 3; for each 16 d (sc & 15) q - dmin (sc >> 4)
        nb = raw.shape[0]
        v = np.arange(256)
        q = ((raw["qs"][:, 32 * (v // 128) + v % 32] >> (2 * ((v % 128) // 32))) & 3).astype(np.float32)
        sc = raw["sc"]
        dl = raw["d"].astype(np.float32)[:, None] * (sc & 15).astype(np.float32)
        ml = raw["dmin"].astype(np.float32)[:, None] * (sc >> 4).astype(np.float32)
        return (q.reshape(nb, 16, 16) * dl[:, :, None] - ml[:, :, None]).astype(np.float32).reshape(-1)[:count]
    if t == IQ2_XXS:
        from reclank.formats import iq2
        return iq2.dequant(raw.view(np.uint8).reshape(-1, 66)).astype(np.float32).reshape(-1)[:count]
    if t in (IQ2_XS, IQ2_S):
        # 32 entries of 8 values: a grid index (IQ2_XS: 9 bits of qs[e]; IQ2_S: qs[e] and 2 bits of qh[e // 4] at
        # 2 (e % 4)) and 8 signs (IQ2_XS: the 7 bits qs[e] >> 9 and their parity; IQ2_S: signs[e]); a scale of
        # 4 bits for each 16 (byte k // 2, low half for even k): d (0.5 + s) / 4
        nb = raw.shape[0]
        e = np.arange(32)
        if t == IQ2_XS:
            idx = raw["qs"].astype(np.int64) & 511
            s7 = (raw["qs"].astype(np.int64) >> 9) & 127
            par = np.array([bin(i).count("1") & 1 for i in range(128)], np.int64)
            sg = s7 | (par[s7] << 7)
            g = _iq_grid64("IQ2XS_GRID", 512)[idx]
        else:
            idx = raw["qs"].astype(np.int64) | (((raw["qh"][:, e // 4] >> (2 * (e % 4))) & 3).astype(np.int64) << 8)
            sg = raw["signs"].astype(np.int64)
            g = _iq_grid64("IQ2S_GRID", 1024)[idx]
        bits = (sg[:, :, None] >> np.arange(8)) & 1
        g = np.where(bits == 1, -g.astype(np.float32), g.astype(np.float32))           # (nb, 32, 8)
        k = np.arange(16)
        sc = (raw["sc"][:, k // 2] >> (4 * (k % 2))) & 15
        db = raw["d"].astype(np.float32)[:, None] * (0.5 + sc.astype(np.float32)) * 0.25
        return (g.reshape(nb, 16, 16) * db[:, :, None]).astype(np.float32).reshape(-1)[:count]
    if t in (IQ1_S, IQ1_M):
        # 32 entries of 8 values in -1, 0, 1 (an 11-bit index into IQ1S_GRID) plus a delta of +-1/8, times a scale
        # (2 s + 1) d. IQ1_S: qs[e] and 3 bits of qh[e // 4] at 3 (e % 4); its 32 values: s the bits 12-14 of
        # qh[j], the delta - where bit 15 is set. IQ1_M: qs[e] and the nibble of qh[e // 2] (low for even e): 3
        # bits of index, the delta - by bit 3; s the 3 bits of sc[k // 4] at 3 (k % 4) for each 16 (k); d the top
        # nibbles of the 4 words of sc.
        nb = raw.shape[0]
        e = np.arange(32)
        if t == IQ1_S:
            qh = raw["qh"].astype(np.int64)
            idx = raw["qs"].astype(np.int64) | (((qh[:, e // 4] >> (3 * (e % 4))) & 7) << 8)
            neg = ((qh[:, e // 4] >> 15) & 1) == 1
            s16 = ((qh >> 12) & 7)[:, np.arange(16) // 2]
            d = raw["d"].astype(np.float32)[:, None]
        else:
            nib = (raw["qh"][:, e // 2].astype(np.int64) >> (4 * (e % 2))) & 15
            idx = raw["qs"].astype(np.int64) | ((nib & 7) << 8)
            neg = (nib & 8) != 0
            sc = raw["sc"].astype(np.int64)
            k = np.arange(16)
            s16 = (sc[:, k // 4] >> (3 * (k % 4))) & 7
            dbits = ((sc[:, 0] >> 12) | ((sc[:, 1] >> 8) & 0xF0) | ((sc[:, 2] >> 4) & 0xF00) | (sc[:, 3] & 0xF000))
            d = dbits.astype(np.uint16).view(np.float16).astype(np.float32)[:, None]
        g = _iq_grid64("IQ1S_GRID", 2048)[idx].view(np.int8).astype(np.float32)        # (nb, 32, 8)
        g = g + np.where(neg, -0.125, 0.125)[:, :, None]
        dl = d * (2 * s16 + 1).astype(np.float32)
        return (g.reshape(nb, 16, 16) * dl[:, :, None]).astype(np.float32).reshape(-1)[:count]
    if t == IQ3_XXS:
        # index i (64 a block) gives values 4 i .. 4 i + 3; part j of 32 values has the word ss[j]:
        # the 7 sign bits of its values 8 l .. 8 l + 7 at 7 l (the 8th their parity), the scale s
        # in bits 28-31: d (0.5 + s) / 2
        nb = raw.shape[0]
        g = _iq3_grid("IQ3XXS_GRID", 256)[raw["qs"].astype(np.int32)].reshape(nb, 8, 32).astype(np.float32)
        ss = raw["ss"].astype(np.uint32)
        l = np.arange(4, dtype=np.uint32)
        s7 = (ss[:, :, None] >> (7 * l)) & 127                                      # (nb, 8, 4)
        par = np.array([bin(i).count("1") & 1 for i in range(128)], np.uint32)
        s8 = s7 | (par[s7] << 7)
        bits = (s8[:, :, :, None] >> np.arange(8, dtype=np.uint32)) & 1             # (nb, 8, 4, 8)
        db = raw["d"].astype(np.float32)[:, None] * (0.5 + (ss >> 28).astype(np.float32)) * 0.5
        out = np.where(bits.reshape(nb, 8, 32) == 1, -g, g) * db[:, :, None]
        return out.astype(np.float32).reshape(-1)[:count]
    if t == Q8_0:
        return (raw["qs"].astype(np.float32) * raw["d"].astype(np.float32)[:, None]).reshape(-1)[:count]
    if t == RQ8_0:
        from reclank.formats.tq6 import unrotate
        v = raw["qs"].astype(np.float32) * raw["d"].astype(np.float32)[:, None]
        return unrotate(v).reshape(-1)[:count]
    if t in (RQ4_K, RQ5_K):
        from reclank.formats.tq6 import unrotate
        return unrotate(_dequant(raw, {RQ4_K: Q4_K, RQ5_K: Q5_K}[t], count)).reshape(-1)
    if t in (Q4_K, Q5_K):
        # 256 values in 4 parts of 64: the low 4 bits of 32 bytes are the
        # first 32 values of a part, the high 4 bits the next 32. Q5_K adds
        # a fifth bit from qh: bit 2j for the low half of part j, 2j + 1 for
        # the high half. Value = d * sc * q - dmin * m for each 32 values.
        nb = raw.shape[0]
        qs = raw["qs"].reshape(nb, 4, 32)
        lo = (qs & 0xF).astype(np.int32)
        hi = (qs >> 4).astype(np.int32)
        if t == Q5_K:
            qh = raw["qh"].astype(np.int32)                    # (nb, 32)
            for j in range(4):
                lo[:, j] |= ((qh >> (2 * j)) & 1) << 4
                hi[:, j] |= ((qh >> (2 * j + 1)) & 1) << 4
        q = np.stack([lo, hi], axis=2).reshape(nb, 8, 32)      # sub-block 2j, 2j + 1
        sc, mn = _k_scales(raw["sc"])
        d = raw["d"].astype(np.float32)[:, None, None]
        dmin = raw["dmin"].astype(np.float32)[:, None, None]
        out = d * sc[:, :, None] * q - dmin * mn[:, :, None]
        return out.astype(np.float32).reshape(-1)[:count]
    if t in (Q6_K, RQ6_K):
        # 256 values in one block. ql holds the low 4 bits, qh the top 2 bits,
        # sc one 8-bit scale for each group of 16, and d the block scale.
        # Use int16 for the work. The scale of a group of 16 is a repeat, not a
        # gather. Thus the temporary arrays stay small.
        nb = raw.shape[0]
        ql = raw["ql"].reshape(nb, 2, 64)
        qh = raw["qh"].reshape(nb, 2, 32)
        sc = raw["sc"].astype(np.int16).reshape(nb, 2, 8)
        d = raw["d"].astype(np.float32)
        q1 = ((ql[:, :, 0:32] & 0x0F) | (((qh >> 0) & 3) << 4)).astype(np.int16) - 32
        q2 = ((ql[:, :, 32:64] & 0x0F) | (((qh >> 2) & 3) << 4)).astype(np.int16) - 32
        q3 = ((ql[:, :, 0:32] >> 4) | (((qh >> 4) & 3) << 4)).astype(np.int16) - 32
        q4 = ((ql[:, :, 32:64] >> 4) | (((qh >> 6) & 3) << 4)).astype(np.int16) - 32
        y1 = q1 * np.repeat(sc[:, :, 0:2], 16, axis=2)
        y2 = q2 * np.repeat(sc[:, :, 2:4], 16, axis=2)
        y3 = q3 * np.repeat(sc[:, :, 4:6], 16, axis=2)
        y4 = q4 * np.repeat(sc[:, :, 6:8], 16, axis=2)
        out = np.concatenate([y1, y2, y3, y4], axis=2)
        out = out.reshape(nb, 256).astype(np.float32) * d[:, None]
        out = out.reshape(-1)[:count]
        if t == RQ6_K:
            from reclank.formats.tq6 import unrotate
            out = unrotate(out).reshape(-1)
        return out
    raise ValueError("dequant for type %s is not implemented" % _TYPE_NAME.get(t, t))



def _dax_node(path):
    """The NUMA node of the persistent memory under path when it is on a mount
    with the dax option (/proc/mounts, /sys/block/<dev>/device/numa_node),
    else None."""
    import os
    try:
        real = os.path.realpath(path)
        best = None
        with open("/proc/mounts") as f:
            for line in f:
                p = line.split()
                if len(p) >= 4 and (real == p[1] or real.startswith(p[1].rstrip("/") + "/")):
                    if best is None or len(p[1]) > len(best[1]):
                        best = p
        if best is None or not any(o == "dax" or (o.startswith("dax=") and o != "dax=never")
                                   for o in best[3].split(",")):
            return None
        dev = os.path.basename(best[0])
        with open("/sys/block/%s/device/numa_node" % dev) as f:
            n = int(f.read())
        return n if n >= 0 else 0
    except (OSError, ValueError):
        return None

class GGUF:
    """Read a GGUF file from a read-only memory map.

    The class gives the same read methods as SafeTensors. Thus the model can
    use a GGUF file in place of a SafeTensors file. The tensor names are
    mapped to the names of this runtime.
    """

    # A GGUF file already holds the quantized weights. Do not build the
    # on-disk weight cache for it.
    use_cache = False
    # The embedding table of the QAT files is Q6_K. Keep the tied output head
    # at that precision. A 4-bit output head changes the first token.
    keep_embedding_bf16 = True

    def __init__(self, path, stage=True, skip=()):
        """stage False: no copy of a file on a DAX mount (_stage_dax), for a
        reader of the metadata only. skip: tensors that the copy leaves out
        (another file has them: GGUFOverlay)."""
        self.path = path
        self._fh = open(path, "rb")
        magic = self._fh.read(4)
        if magic != b"GGUF":
            raise ValueError("not a GGUF file: %s" % path)
        self.version = struct.unpack("<I", self._fh.read(4))[0]
        n_tensors = struct.unpack("<Q", self._fh.read(8))[0]
        n_kv = struct.unpack("<Q", self._fh.read(8))[0]
        self.meta = {}
        for _ in range(n_kv):
            key = _read_string(self._fh)
            t = struct.unpack("<I", self._fh.read(4))[0]
            self.meta[key] = _read_meta(self._fh, t)
        self.tensors = {}
        self._order = []
        for _ in range(n_tensors):
            name = _read_string(self._fh)
            nd = struct.unpack("<I", self._fh.read(4))[0]
            dims = struct.unpack("<%dQ" % nd, self._fh.read(8 * nd))
            t = struct.unpack("<I", self._fh.read(4))[0]
            off = struct.unpack("<Q", self._fh.read(8))[0]
            self.tensors[name] = (dims, t, off)
            self._order.append(name)
        if any(t in ROT_BASE for _d, t, _o in self.tensors.values()):
            want = rotation_meta()
            got = {k: meta_get(self.meta, k) for k in want}
            if got != want:
                raise ValueError("%s: RQ8_0 tensors of another rotation (%s; this build: %s)"
                                 % (path, got, want))
        align = int(self.meta.get("general.alignment", 32))
        self._base = (self._fh.tell() + align - 1) // align * align
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            self._mm.madvise(mmap.MADV_HUGEPAGE)
        except (AttributeError, OSError):
            pass
        self._stage = []
        self.staged = False
        self.stage_node = None
        self.expert_node = None
        self._skip = set(skip)
        if stage:
            self._stage_dax()
        # Map the runtime names to the GGUF names. A model that this module
        # does not map (Qwen3.5) reads its tensors by GGUF name (raw).
        self._to_gguf = {}
        for gname in self._order:
            try:
                self._name(gname)
            except KeyError:
                continue
            self._to_gguf[self._name(gname)] = gname

    # ---- name mapping -----------------------------------------------------

    @staticmethod
    def _name(gname):
        """Return the runtime name of one GGUF tensor name."""
        if gname in _GLOBAL_NAMES:
            return _PREFIX + _GLOBAL_NAMES[gname]
        m = re.match(r"blk\.(\d+)\.(.+)", gname)
        if m:
            idx, suffix = m.group(1), m.group(2)
            target = _BLOCK_NAMES.get(suffix)
            if target is None:
                raise KeyError("unknown block tensor %s" % gname)
            if target == "layer_scalar":
                return _PREFIX + "layers.%s.layer_scalar" % idx
            return _PREFIX + "layers.%s.%s" % (idx, target)
        raise KeyError("unknown tensor %s" % gname)

    def _stage_dax(self):
        """A file on a DAX mount (persistent memory, Optane in App Direct
        mode): the map reads the module itself, and only the threads of its
        NUMA node read it fast (about 10-13 GB/s on the 2-socket Xeon; a
        thread of the other socket 0.4 GB/s, as each remote read updates the
        directory in the module). So the tensors go into memory of the
        process on the node of the module (RECLANK_DAX_PLACE=interleave: over
        all the nodes), copied by threads of that node; QwenGPU then copies
        the experts to the other node (RECLANK_GPU_NUMA_COPY); the tensors of RECLANK_DAX_KEEP (by default
        the n-gram table, per_layer_token_embd.weight: 51 GB of rows that a
        step reads a few of) stay on the module. RECLANK_DAX_STAGE=0: no
        copy. The routed experts (the tensors *_exps.*) go to the node of
        RECLANK_DAX_EXPERTS: "auto" (the default) the node of the module if
        all the staged tensors take at most 85% of its memory, else the
        other node (the Q8_0 experts of Qwen3.8 are 131 GB, node 1 of the
        Xeon 129 GB: the threads of node 1 read the module and write the
        pages on node 0); or a node. self.expert_node is that node."""
        import ctypes
        import os
        import sys
        import time
        if os.environ.get("RECLANK_DAX_STAGE", "1") == "0":
            return
        node = _dax_node(self.path)
        if node is None:
            return
        from reclank.runtime import numa
        keep = set(os.environ.get("RECLANK_DAX_KEEP", "per_layer_token_embd.weight").split(","))
        keep |= getattr(self, "_skip", set())
        place = os.environ.get("RECLANK_DAX_PLACE", "node")
        self.stage_node = None if place == "interleave" else node
        staged_bytes = sum(tensor_bytes(d, t) for n, (d, t, _o) in self.tensors.items()
                           if n not in keep)
        xopt = os.environ.get("RECLANK_DAX_EXPERTS", "auto")
        xnode = node
        if xopt != "auto":
            xnode = int(xopt)
        elif place != "interleave" and staged_bytes > 0.85 * numa.node_bytes(node):
            others = sorted(set(numa.node_of_cpu().values()) - {node})
            if others:
                xnode = others[0]
        self.expert_node = None if place == "interleave" else xnode
        # the byte ranges of the staged tensors, in runs of adjacent tensors
        # of the same node
        spans = []
        for name in self._order:
            dims, t, off = self.tensors[name]
            lo = self._base + off
            hi = lo + tensor_bytes(dims, t)
            if name in keep:
                continue
            nd = xnode if "_exps." in name else node
            if spans and lo - spans[-1][1] < (1 << 20) and spans[-1][2] == nd:
                spans[-1][1] = max(spans[-1][1], hi)
            else:
                spans.append([lo, hi, nd])
        if not spans:
            return
        cpus = sorted(numa.node_cpus(node)) or None
        t0 = time.time()
        total = 0
        from concurrent.futures import ThreadPoolExecutor

        def pin():
            if cpus:
                os.sched_setaffinity(0, cpus)
        src0 = np.frombuffer(self._mm, dtype=np.uint8).ctypes.data
        chunk = 32 << 20
        # The tensors for the other node: the threads of the module's node
        # copy a block into a buffer of their node, the threads of the other
        # node copy it on (their pages, faulted and written locally): the
        # threads of node 1 writing the pages of node 0 went at 1.8 GB/s.
        xcpus = sorted(numa.node_cpus(xnode)) if xnode != node and place != "interleave" else []

        def pin_x():
            os.sched_setaffinity(0, xcpus)
        block = 512 << 20
        with ThreadPoolExecutor(min(16, len(cpus or [0]) or 1), initializer=pin) as ex, \
                ThreadPoolExecutor(min(16, len(xcpus) or 1), initializer=pin_x if xcpus else None) as ex2:
            bounce = [numa.empty_on(block, np.uint8, node) for _ in range(2)] if xcpus else None
            for lo, hi, nd in spans:
                a = numa.empty_interleaved(hi - lo) if place == "interleave" else \
                    numa.empty_on(hi - lo, np.uint8, nd)
                dst0 = a.ctypes.data
                if not xcpus or nd == node:
                    list(ex.map(lambda o: ctypes.memmove(dst0 + o, src0 + lo + o, min(chunk, hi - lo - o)),
                                range(0, hi - lo, chunk)))
                else:
                    pend = [[], []]
                    for k, o in enumerate(range(0, hi - lo, block)):
                        n = min(block, hi - lo - o)
                        for f in pend[k % 2]:
                            f.result()              # the copy on that last read this buffer
                        b0 = bounce[k % 2].ctypes.data
                        list(ex.map(lambda p, b0=b0, o=o, n=n: ctypes.memmove(
                            b0 + p, src0 + lo + o + p, min(chunk, n - p)), range(0, n, chunk)))
                        pend[k % 2] = [ex2.submit(ctypes.memmove, dst0 + o + p, b0 + p, min(chunk, n - p))
                                       for p in range(0, n, chunk)]
                    for f in pend[0] + pend[1]:
                        f.result()
                self._stage.append((lo, hi, a))
                total += hi - lo
        self.staged = True
        if os.environ.get("RECLANK_QUIET") != "1":
            dt = time.time() - t0
            print("%s on a DAX mount (node %d): %.1f GB into memory in %.1f s (%.1f GB/s)%s; "
                  "kept on the module: %s" % (os.path.basename(self.path), node, total / 1e9, dt,
                                               total / 1e9 / max(dt, 1e-9),
                                               "" if xnode == node else ", the experts on node %d" % xnode,
                                               ", ".join(sorted(keep - self._skip)) +
                                               (" and %d tensors of another file" % len(self._skip)
                                                if self._skip else "")),
                  file=sys.stderr)

    def _buf_at(self, pos, n):
        """The buffer and offset of n bytes at pos of the file: a staged copy
        (_stage_dax), or the map."""
        for lo, hi, a in self._stage:
            if lo <= pos and pos + n <= hi:
                return a, pos - lo
        return self._mm, pos

    def raw(self, gname):
        """The blocks of a tensor by its GGUF name, as a structured array
        (a view of the map, or of the staged copy of a file on a DAX mount),
        with its dims (ggml order) and type."""
        dims, t, off = self.tensors[gname]
        if t in _ROW_BYTES:
            n = _ROW_BYTES[t](int(dims[0])) * int(np.prod(dims[1:]))
            buf, o = self._buf_at(self._base + off, n)
            return np.frombuffer(buf, dtype=np.uint8, count=n, offset=o), dims, t
        dt = _BLOCK_DT.get(t)
        if dt is None:
            raise ValueError("type %s is not implemented" % _TYPE_NAME.get(t, t))
        bv, _bb = _BLOCK[t]
        n = int(np.prod(dims)) // bv
        buf, o = self._buf_at(self._base + off, n * np.dtype(dt).itemsize)
        return np.frombuffer(buf, dtype=dt, count=n, offset=o), dims, t

    def drop_cache(self):
        """Drop the pages of the file from the page cache and from the map
        (its tensors were copied: GGUFOverlay experts). The map stays valid;
        a later read faults the pages in again."""
        try:
            self._mm.madvise(mmap.MADV_DONTNEED)
        except (AttributeError, OSError, ValueError):
            pass
        try:
            os.posix_fadvise(self._fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            pass

    def advise_random(self, gname):
        """No read-ahead and no huge pages on the bytes of a tensor (random
        rows: the n-gram table). With the huge pages of __init__, a fault of
        one row of 160 bytes reads 2 MB: 512 tokens read 3 to 5 GB."""
        dims, t, off = self.tensors[gname]
        raw, _d, _t = self.raw(gname)
        lo = self._base + off
        lo -= lo % mmap.PAGESIZE
        n = self._base + off + raw.nbytes - lo
        for adv in ("MADV_NOHUGEPAGE", "MADV_RANDOM"):
            try:
                self._mm.madvise(getattr(mmap, adv), lo, n)
            except (AttributeError, OSError, ValueError):
                pass

    def dequant(self, gname, rows=None):
        """float32 values of a tensor by GGUF name, in the shape of NumPy
        (dims reversed). rows selects rows of a 2-D tensor (or the first
        index of a 3-D one)."""
        raw, dims, t = self.raw(gname)
        shape = tuple(reversed(dims))
        if t in _ROW_BYTES:
            return self._dequant_rows(gname, raw, dims, t, rows)
        if rows is None:
            return _dequant(raw, t, int(np.prod(dims))).reshape(shape)
        bv, _bb = _BLOCK[t]
        per = int(np.prod(shape[1:])) // bv
        rows = np.asarray(rows).reshape(-1)
        blocks = raw.reshape(-1, per)[rows].reshape(-1)
        return _dequant(blocks, t, len(rows) * per * bv).reshape((len(rows),) + shape[1:])

    def _dequant_rows(self, gname, raw, dims, t, rows):
        """dequant of the row types of this runtime (NV4, E4M3_ROWS)."""
        shape = tuple(int(d) for d in reversed(dims))
        cols = shape[-1]
        per = int(np.prod(shape[1:-1])) if len(shape) > 2 else 1    # the rows of one index
        idx = np.arange(shape[0]) if rows is None else np.asarray(rows, dtype=np.int64).reshape(-1)
        ids = (idx[:, None] * per + np.arange(per)[None, :]).reshape(-1)
        if t == E4M3_ROWS:
            scale = self.dequant(gname.replace(".weight", ".scale")).reshape(-1)[0]
            out = E4M3_VALUES[raw.reshape(-1, cols)[ids]] * scale
        else:
            from reclank.backends.cpu import cops
            out = cops.kq_rows(raw, t, cols, ids)
        return out.reshape((len(idx),) + shape[1:])

    def _gguf(self, hf_name):
        try:
            return self._to_gguf[hf_name]
        except KeyError:
            raise KeyError("no GGUF tensor for %s" % hf_name) from None

    # ---- read methods (the SafeTensors interface) -------------------------

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        try:
            self._mm.close()
        except BufferError:
            pass
        self._fh.close()

    def release_pages(self):
        """Do nothing.

        The int4 data of the model is a view into the file map. The pages must
        stay in the map. The system can drop a clean page at any time and read
        it again when the code needs it.
        """

    def names(self):
        """Return all tensor names of this runtime."""
        return list(self._to_gguf)

    def shape(self, hf_name):
        """Return the shape of one tensor. The GGUF order is reversed."""
        dims, _t, _o = self.tensors[self._gguf(hf_name)]
        return tuple(reversed(dims))

    def dtype(self, hf_name):
        """Return the GGUF type name of one tensor."""
        _d, t, _o = self.tensors[self._gguf(hf_name)]
        return _TYPE_NAME[t]

    def tensor_bytes(self, hf_name):
        """Return the byte count that one tensor takes in the file.

        A quantized tensor holds whole blocks. The count uses the block table,
        so the method reads no tensor data.
        """
        dims, t, _o = self.tensors[self._gguf(hf_name)]
        count = 1
        for d in dims:
            count *= int(d)
        values, block = _BLOCK[t]
        return count // values * block

    def _blocks(self, hf_name, first, nblk):
        """Return the structured block array for a block range."""
        dims, t, off = self.tensors[self._gguf(hf_name)]
        dt = _BLOCK_DT.get(t)
        if dt is None:
            raise ValueError("type %s is not implemented" % _TYPE_NAME.get(t, t))
        return np.frombuffer(self._mm, dtype=dt, count=nblk,
                             offset=self._base + off + first * dt.itemsize)

    def _bf12_rows(self, hf_name, start=0, stop=None):
        """The bfloat16 bits (uint16, rows x cols) of rows start to stop of a BF12 matrix."""
        from reclank.backends.cpu import cops
        raw, dims, _t = self.raw(self._gguf(hf_name))
        cols, rows = int(dims[0]), int(np.prod(dims[1:]))
        stop = rows if stop is None else stop
        rb = _ROW_BYTES[BF12](cols)
        return cops.kq_bf12_to_bf16(raw[start * rb:stop * rb], stop - start, cols)

    def get(self, hf_name, dtype=np.float32):
        """Return one tensor as a float32 array in the runtime shape."""
        dims, t, _o = self.tensors[self._gguf(hf_name)]
        if t == BF12:
            arr = ops.bf16_to_f32(self._bf12_rows(hf_name)).reshape(tuple(reversed(dims)))
            return arr if dtype is None or arr.dtype == np.dtype(dtype) else arr.astype(dtype)
        count = int(np.prod(dims))
        bv, _bb = _BLOCK[t]
        nblk = count // bv
        raw = self._blocks(hf_name, 0, nblk)
        arr = _dequant(raw, t, count).reshape(tuple(reversed(dims)))
        if dtype is not None and arr.dtype != np.dtype(dtype):
            arr = arr.astype(dtype)
        return arr

    def get_bf16(self, hf_name):
        """Return the tensor as raw bfloat16 values.

        For a Q6_K tensor, dequantize a block range and convert it to bfloat16
        at once. Then the float32 data stays in the cache.
        """
        dims, t, _o = self.tensors[self._gguf(hf_name)]
        if t == BF12:
            return self._bf12_rows(hf_name).reshape(tuple(reversed(dims)))
        if t != Q6_K:
            return to_bf16(self.get(hf_name))
        nb = int(np.prod(dims)) // 256
        out = np.empty(nb * 256, dtype=np.uint16)
        step = 1 << 12
        for b0 in range(0, nb, step):
            n = min(step, nb - b0)
            f = _dequant(self._blocks(hf_name, b0, n), Q6_K, n * 256)
            out[b0 * 256:(b0 + n) * 256] = to_bf16(f)
        return out.reshape(tuple(reversed(dims)))

    def q6k_blocks(self, hf_name):
        """Return the Q6_K blocks of a 2-D tensor as a view.

        The result has shape (rows, blocks in one row). The data points into
        the file map. Do not change it.
        """
        dims, t, _o = self.tensors[self._gguf(hf_name)]
        if t != Q6_K:
            raise ValueError("%s is %s, not Q6_K" % (hf_name, _TYPE_NAME.get(t, t)))
        if len(dims) != 2:
            raise ValueError("%s is not a 2-D tensor" % hf_name)
        cols = int(dims[0])
        rows = int(dims[1])
        if cols % 256:
            raise ValueError("%s has %d columns, not a multiple of 256" % (hf_name, cols))
        bpr = cols // 256
        return self._blocks(hf_name, 0, rows * bpr).reshape(rows, bpr)

    def q6k_bytes(self, hf_name):
        """Return the Q6_K blocks of a 2-D tensor as bytes.

        The result has shape (rows, blocks in one row * 210). Give it to the C
        kernel. The data points into the file map. Do not change it.
        """
        blocks = self.q6k_blocks(hf_name)
        return blocks.view(np.uint8).reshape(blocks.shape[0], blocks.shape[1] * 210)

    def q6k_dequant(self, blocks, cols):
        """Return float32 values from a Q6_K block slice.

        blocks has one row for each output row. cols is the value count in one
        row.
        """
        flat = np.asarray(blocks).reshape(-1)
        return _dequant(flat, Q6_K, flat.size * 256).reshape(-1, cols)

    def get_rows(self, hf_name, start, stop, dtype=np.float32):
        """Return a row range of a 2-D tensor."""
        dims, t, _o = self.tensors[self._gguf(hf_name)]
        if len(dims) != 2:
            raise ValueError("%s is not 2-D" % hf_name)
        if t == BF12:
            arr = ops.bf16_to_f32(self._bf12_rows(hf_name, start, stop))
            return arr if dtype is None or arr.dtype == np.dtype(dtype) else arr.astype(dtype)
        shape = tuple(reversed(dims))
        bv, _bb = _BLOCK[t]
        nblk_row = shape[-1] // bv
        raw = self._blocks(hf_name, start * nblk_row, (stop - start) * nblk_row)
        arr = _dequant(raw, t, (stop - start) * shape[-1]).reshape((stop - start,) + shape[1:])
        if dtype is not None and arr.dtype != np.dtype(dtype):
            arr = arr.astype(dtype)
        return arr

    def take_rows(self, hf_name, rows, dtype=np.float32):
        """Return the rows of a 2-D tensor in the order of the list rows.

        The function gathers the blocks of every row, then dequantizes them in
        one operation. An embedding lookup of a prompt then does not do one
        dequant for each token.
        """
        dims, t, _o = self.tensors[self._gguf(hf_name)]
        if len(dims) != 2:
            raise ValueError("%s is not 2-D" % hf_name)
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        cols = int(dims[0])
        bv, _bb = _BLOCK[t]
        nblk_row = cols // bv
        table = self._blocks(hf_name, 0, int(dims[1]) * nblk_row)
        if t in (Q6_K, Q4_K, Q5_K, Q4_0) and dtype == np.float32:
            from reclank.backends.cpu import cops
            if cops.available():
                if t == Q6_K:
                    return cops.q6k_rows(table.view(np.uint8), rows, cols)
                if t == Q4_0:
                    return cops.q4_0_rows(table.view(np.uint8), rows, cols)
                return cops.kq45_rows(table.view(np.uint8), rows, cols, t == Q5_K)
        raw = table.reshape(-1, nblk_row)[rows].reshape(-1)
        arr = _dequant(raw, t, rows.size * cols).reshape(rows.size, cols)
        if dtype is not None and arr.dtype != np.dtype(dtype):
            arr = arr.astype(dtype)
        return arr

    def get_row(self, hf_name, row, dtype=np.float32):
        return self.get_rows(hf_name, row, row + 1, dtype=dtype)[0]

    # ---- the int4 fast path ----------------------------------------------

    def int4_packed(self, hf_name):
        """Return the Q4_0 tensor in the int4 layout of this runtime.

        Return (packed, scales). packed is uint8 with two values in each byte.
        scales is float32 with one value for each group of 32 columns.

        The runtime uses the block layout of Q4_0. One block holds 32 values in
        18 bytes: a float16 scale and 16 nibble bytes. The value of a nibble is
        the nibble minus 8. The layout is the same. Thus the function copies no
        data. packed is a view into the file map.

        A Q4X tensor (the weightkeeper's) gives its KQ_Q4X bytes in the same
        shape and None for the scales (they are in the groups).
        """
        dims, t, _o = self.tensors[self._gguf(hf_name)]
        if t not in (Q4_0, Q4X):
            raise ValueError("%s is %s, not Q4_0" % (hf_name, _TYPE_NAME.get(t, t)))
        shape = tuple(reversed(dims))
        count = int(np.prod(dims))
        nblk = count // 32
        raw = self._blocks(hf_name, 0, nblk)
        groups = shape[-1] // 32
        packed = raw.view(np.uint8).reshape(shape[:-1] + (groups, 18))
        if t == Q4X:
            return packed, None
        scales = raw["d"].astype(np.float32).reshape(shape[:-1] + (groups,))
        return packed, np.ascontiguousarray(scales)

    def int4_row_slice(self, hf_name, start, stop):
        """Return the Q4_0 rows [start, stop) in the int4 layout.

        Use this method for a large tensor. A full 3-D expert tensor is too
        large for the memory.
        """
        dims, t, _o = self.tensors[self._gguf(hf_name)]
        if t not in (Q4_0, Q4X) or len(dims) != 3:
            raise ValueError("%s is not a 3-D Q4_0 tensor" % hf_name)
        shape = tuple(reversed(dims))          # (experts, out, in)
        nblk_row = shape[-1] // 32
        first = start * shape[1] * nblk_row
        raw = self._blocks(hf_name, first, (stop - start) * shape[1] * nblk_row)
        packed = raw.view(np.uint8).reshape((stop - start, shape[1], nblk_row, 18))
        if t == Q4X:
            # (an expert's rows are whole groups of 16: its bytes are its own)
            return packed, None
        scales = raw["d"].astype(np.float32).reshape((stop - start, shape[1], nblk_row))
        return packed, np.ascontiguousarray(scales)

    # ---- the configuration ------------------------------------------------

    def text_config(self):
        """Return a Hugging Face text_config dict from the GGUF metadata (the
        keys of the file's architecture: gemma4, or gemma4-assistant for a
        drafter)."""
        a = self.meta.get("general.architecture", "gemma4")
        m = {("gemma4." + k[len(a) + 1:] if k.startswith(a + ".") else k): v for k, v in self.meta.items()}
        head_kv = np.asarray(m["gemma4.attention.head_count_kv"])
        if head_kv.ndim == 0:
            # The E4B file gives one value for every layer.
            head_kv = np.repeat(head_kv, int(m["gemma4.block_count"]))
        pattern = np.asarray(m["gemma4.attention.sliding_window_pattern"])
        layer_types = ["sliding_attention" if bool(p) else "full_attention" for p in pattern]
        sliding = [i for i, t in enumerate(layer_types) if t == "sliding_attention"]
        full = [i for i, t in enumerate(layer_types) if t == "full_attention"]
        # The 12B and the 26B reuse the key as the value in a global layer, so
        # those layers have no value projection. The E4B has one there.
        has_v = any(("blk.%d.attn_v.weight" % i) in self.tensors for i in full)
        # The E2B file gives a size for each layer (the shared layers have a
        # wider feed-forward part); the others give one value.
        ffn = np.asarray(m["gemma4.feed_forward_length"]).reshape(-1)
        ffn = int(ffn[0]) if len(set(ffn.tolist())) == 1 else [int(v) for v in ffn]
        cfg = {
            "hidden_size": int(m["gemma4.embedding_length"]),
            "intermediate_size": ffn,
            "num_hidden_layers": int(m["gemma4.block_count"]),
            "num_attention_heads": int(m["gemma4.attention.head_count"]),
            "num_key_value_heads": int(head_kv[sliding[0]]) if sliding else int(head_kv[0]),
            "head_dim": int(m["gemma4.attention.key_length_swa"]),
            "global_head_dim": int(m["gemma4.attention.key_length"]),
            "num_global_key_value_heads": int(head_kv[full[0]]) if full else int(head_kv[0]),
            "rms_norm_eps": float(m["gemma4.attention.layer_norm_rms_epsilon"]),
            "vocab_size": 262144,
            "max_position_embeddings": int(m["gemma4.context_length"]),
            "sliding_window": int(m["gemma4.attention.sliding_window"]),
            "final_logit_softcapping": (float(m["gemma4.final_logit_softcapping"])
                                        if "gemma4.final_logit_softcapping" in m else None),
            "attention_k_eq_v": not has_v,
            "num_kv_shared_layers": int(m.get("gemma4.attention.shared_kv_layers", 0) or 0),
            "hidden_size_per_layer_input": int(
                m.get("gemma4.embedding_length_per_layer_input", 0) or 0),
            "vocab_size_per_layer_input": 262144,
            "layer_types": layer_types,
            "rope_parameters": {
                "sliding_attention": {"rope_theta": float(m["gemma4.rope.freq_base_swa"])},
                "full_attention": {
                    "rope_theta": float(m["gemma4.rope.freq_base"]),
                    "partial_rotary_factor": 0.25,
                },
            },
        }
        if "gemma4.expert_count" in m:
            cfg["num_experts"] = int(m["gemma4.expert_count"])
            cfg["top_k_experts"] = int(m["gemma4.expert_used_count"])
            cfg["moe_intermediate_size"] = int(m["gemma4.expert_feed_forward_length"])
        return cfg

    # ---- the tokenizer ----------------------------------------------------

    def meta_strings(self, key):
        """Return one metadata string array. Read the data from the file.

        The reader keeps a large string array on the disk. It stores the file
        offset in the metadata. This method reads the array.
        """
        item = self.meta[key]
        if not isinstance(item, dict) or "__array__" not in item:
            return list(item)
        n = item["__array__"]
        pos = item["offset"]
        mm = self._mm
        out = []
        for _ in range(n):
            ln = struct.unpack_from("<Q", mm, pos)[0]
            pos += 8
            out.append(mm[pos:pos + ln].decode("utf-8", "replace"))
            pos += ln
        return out

    def tokenizer_json(self):
        """Return the tokenizer data in the form of a tokenizer.json dict.

        The GGUF token type gives the kind of each token. Type 3 is a control
        token and type 4 is a user token. These are the added tokens of the
        Hugging Face file. Type 6 is a byte token, so the byte fallback is on.
        """
        m = self.meta
        tokens = self.meta_strings("tokenizer.ggml.tokens")
        merges = self.meta_strings("tokenizer.ggml.merges")
        types = np.asarray(m["tokenizer.ggml.token_type"])
        vocab = {t: i for i, t in enumerate(tokens)}
        added = []
        for i, t in enumerate(tokens):
            if i < types.size and int(types[i]) in (3, 4):
                added.append({"content": t, "id": i, "special": True})
        unk_id = int(m.get("tokenizer.ggml.unknown_token_id", 0))
        return {
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": merges,
                "byte_fallback": bool((types == 6).any()),
                "unk_token": tokens[unk_id],
            },
            "added_tokens": added,
            # The ids that the GGUF metadata declares. The end token of the
            # metadata is the end of a turn, not the <eos> token.
            "bos_id": int(m.get("tokenizer.ggml.bos_token_id", 0)),
            "eos_id": int(m.get("tokenizer.ggml.eos_token_id", 0)),
            "pad_id": int(m.get("tokenizer.ggml.padding_token_id", 0)),
            # The end of a turn ends a chat answer. The metadata declares the
            # <eos> token, so add the end-of-turn tokens as well.
            "stop_ids": [int(m.get("tokenizer.ggml.eos_token_id", 0))] + [
                i for i, s in enumerate(tokens) if s in ("<turn|>", "<end_of_turn>")
            ],
        }


# The pre-tokenizers of byte-level BPE files (tokenizer.ggml.pre) that bpe_tokenizer_data knows: the
# pattern of the Split step of their tokenizer.json, and ignore_merges.
_BPE_PRE = {
    "lfm2": (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|"
             r"\s*[\r\n]+|\s+(?!\S)|\s+", True),
    # Qwen3.5 to Qwen3.8 (llama.cpp's qwen35: the pattern of their tokenizer.json, NFC; byteshape's
    # Qwen3.8-27B GGUF files have no tokenizer.json beside them)
    "qwen35": (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+"
               r"[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", False, {"type": "NFC"}),
    # Qwen4-35B-A3B (llama.cpp's qwen4; tokenizer-compat/tokenizer.json: ignore_merges=True, no normalizer)
    "qwen4": (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+"
              r"[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", True, None),
    # Hy4-flash (llama.cpp's hy_v4; tencent/Hy4-flash tokenizer.json): three isolated splits in turn
    # (digits by 3, runs of CJK and kana, then the words), no normalizer
    "hy_v4": ((r"\p{N}{1,3}", "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
               r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+|"
               r" ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"), False, {"type": "Sequence", "normalizers": []}),
}


def bpe_tokenizer_data(g):
    """The tokenizer.json data (dict) of a byte-level BPE GGUF file (tokenizer.ggml.model gpt2) with a
    known pre-tokenizer (_BPE_PRE), for QwenTokenizer; None for another file. The control and user
    tokens (token types 3, 4) are the added tokens; bos_token the text of the bos id."""
    m = g.meta
    pre = _BPE_PRE.get(m.get("tokenizer.ggml.pre"))
    if m.get("tokenizer.ggml.model") != "gpt2" or pre is None:
        return None
    tokens = g.meta_strings("tokenizer.ggml.tokens")
    types = np.asarray(m["tokenizer.ggml.token_type"])
    bos = m.get("tokenizer.ggml.bos_token_id")
    return {
        "model": {"type": "BPE", "vocab": {t: i for i, t in enumerate(tokens)},
                  "merges": g.meta_strings("tokenizer.ggml.merges"), "ignore_merges": pre[1]},
        "added_tokens": [{"content": t, "id": i, "special": True} for i, t in enumerate(tokens)
                         if i < types.size and int(types[i]) in (3, 4)],
        "normalizer": pre[2] if len(pre) > 2 else None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": r}, "behavior": "Isolated", "invert": False}
            for r in (pre[0] if isinstance(pre[0], tuple) else (pre[0],))] + [
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
        "bos_token": tokens[int(bos)] if bos is not None else "",
    }


class GGUFSplit(GGUF):
    """A model in split GGUF files (name-00001-of-0000N.gguf, as llama.cpp
    gguf-split writes them). The first file has the metadata; each file has
    its own tensors. raw() and dequant() read a tensor from its file.

        g = open_gguf("model-00001-of-00004.gguf")
    """

    def __init__(self, path):
        m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", path)
        if m is None:
            raise ValueError("not the name of a split GGUF file: %s" % path)
        prefix, count = m.group(1), int(m.group(3))
        self.path = path
        self.parts = [GGUF("%s-%05d-of-%05d.gguf" % (prefix, i, count))
                      for i in range(1, count + 1)]
        self.meta = self.parts[0].meta
        self.version = self.parts[0].version
        self.tensors, self._where, self._order = {}, {}, []
        for p in self.parts:
            for name in p._order:
                self.tensors[name] = p.tensors[name]
                self._where[name] = p
                self._order.append(name)
        n = int(self.meta.get("split.tensors.count", len(self.tensors)))
        if n != len(self.tensors):
            raise ValueError("the split files have %d tensors, not %d" % (len(self.tensors), n))
        self._to_gguf = {}

    def raw(self, gname):
        return self._where[gname].raw(gname)

    def advise_random(self, gname):
        return self._where[gname].advise_random(gname)

    def meta_strings(self, key):
        return self.parts[0].meta_strings(key)

    def attach(self, path):
        """Add the tensors of another file (the MTP layer of a model in its own
        file). The names of the file must be new."""
        p = GGUF(path)
        for name in p._order:
            if name in self.tensors:
                raise ValueError("%s has the tensor %s of the model" % (path, name))
            self.tensors[name] = p.tensors[name]
            self._where[name] = p
            self._order.append(name)
        self.parts.append(p)
        return p

    def close(self):
        for p in self.parts:
            p.close()


class GGUFOverlay(GGUF):
    """A model file with the tensors of other files over its own: the
    experts in another form (scripts/convert_q8_gguf.py --experts-only) take
    the place of those of the model. The model file stages from a DAX mount
    only the tensors that stay (the experts it no longer gives are left on
    the module), so the experts of the overlay come from their own map:
    QwenGPU copies them to the memory of the nodes (_numa_copy_experts).

        g = GGUFOverlay("model.gguf", ["experts.gguf"])
    """

    def __init__(self, path, overs):
        self.path = path
        self.over = [GGUF(p, stage=False) for p in overs]
        names = set()
        for o in self.over:
            names |= set(o.tensors)
        self.base = open_gguf(path) if not names else (
            GGUFSplit(path) if re.search(r"-\d{5}-of-\d{5}\.gguf$", path) else GGUF(path, skip=names))
        self.parts = [self.base] + self.over
        self.meta = self.base.meta
        self.version = self.base.version
        self.tensors = dict(self.base.tensors)
        self._where = {n: self.base for n in self.base.tensors}
        self._order = list(self.base._order)
        for o in self.over:
            for name in o._order:
                if name not in self.tensors:
                    raise ValueError("%s: %s is not a tensor of the model" % (o.path, name))
                old, new = self.tensors[name], o.tensors[name]
                if tuple(old[0]) != tuple(new[0]):
                    raise ValueError("%s: %s has dims %s, the model %s" % (o.path, name, new[0], old[0]))
                self.tensors[name] = new
                self._where[name] = o
        rot = [t for _d, t, _o in self.tensors.values() if t in ROT_BASE]
        if rot:
            want = rotation_meta()
            for p in self.parts:
                if any(t in ROT_BASE for _d, t, _o in p.tensors.values()):
                    got = {k: meta_get(p.meta, k) for k in want}
                    if got != want:
                        raise ValueError("%s: another rotation (%s)" % (p.path, got))
        self.staged = getattr(self.base, "staged", False)
        self.stage_node = getattr(self.base, "stage_node", None)
        self.expert_node = None
        self.experts_mapped = any("_exps." in n for o in self.over for n in o.tensors)
        self._stage = getattr(self.base, "_stage", [])
        self._to_gguf = {}

    def raw(self, gname):
        return self._where[gname].raw(gname)

    def advise_random(self, gname):
        return self._where[gname].advise_random(gname)

    def meta_strings(self, key):
        return self.base.meta_strings(key)

    def close(self):
        for p in self.parts:
            p.close()


class GGUFAttached:
    """A model's tensors (a GGUF, or the weightkeeper's view: keep.KeptGGUF)
    with the new tensors of other files beside them: the MTP layer of
    Qwen3.6 in a file of its own (its tensors are cut from unsloth's MTP
    GGUF). The tensors of the files take raw, dequant and advise_random;
    the rest is the model's."""

    def __init__(self, base, paths):
        self.base = base
        self.attached = [GGUF(p, stage=False) for p in paths]
        self.tensors = dict(base.tensors)
        self._order = list(base._order)
        self._where = {}
        for p in self.attached:
            for name in p._order:
                if name in self.tensors:
                    raise ValueError("%s has the tensor %s of the model" % (p.path, name))
                self.tensors[name] = p.tensors[name]
                self._where[name] = p
                self._order.append(name)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def raw(self, gname):
        p = self._where.get(gname)
        return p.raw(gname) if p is not None else self.base.raw(gname)

    def dequant(self, gname, rows=None):
        p = self._where.get(gname)
        return p.dequant(gname, rows) if p is not None else self.base.dequant(gname, rows)

    def advise_random(self, gname):
        p = self._where.get(gname)
        return p.advise_random(gname) if p is not None else self.base.advise_random(gname)

    def close(self):
        for p in self.attached:
            p.close()
        self.base.close()


def open_gguf(path):
    """A GGUF file, or the first file of a split model (GGUFSplit)."""
    if re.search(r"-\d{5}-of-\d{5}\.gguf$", path):
        return GGUFSplit(path)
    return GGUF(path)


# ---- the writer ----

_W_SCALAR = {int: 11, float: 6, bool: 7}


def _w_string(f, s):
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def _w_value(f, v):
    """A metadata value: its type, then the value. int is int64, float is
    float32; a list has one type for all its items."""
    if isinstance(v, str):
        f.write(struct.pack("<I", _STRING))
        _w_string(f, v)
    elif isinstance(v, bool):
        f.write(struct.pack("<IB", 7, int(v)))
    elif isinstance(v, int):
        f.write(struct.pack("<Iq", 11, v))
    elif isinstance(v, float):
        f.write(struct.pack("<If", 6, v))
    elif isinstance(v, (list, tuple)):
        f.write(struct.pack("<I", _ARRAY))
        if v and isinstance(v[0], str):
            f.write(struct.pack("<IQ", _STRING, len(v)))
            for x in v:
                _w_string(f, x)
        elif v and isinstance(v[0], float):
            f.write(struct.pack("<IQ", 6, len(v)))
            f.write(np.asarray(v, dtype="<f4").tobytes())
        else:
            f.write(struct.pack("<IQ", 11, len(v)))
            f.write(np.asarray(v, dtype="<i8").tobytes())
    else:
        raise TypeError("metadata value %r" % (v,))


def rotation_meta():
    """The metadata of the rotation of the RQ8_0 tensors of a file: the
    tables of this build (backends/include/tq6_tables.h)."""
    from reclank.formats.tq6 import SIGN_BITS
    return {"reclank.rotation.group": 32, "reclank.rotation.signs": int(SIGN_BITS),
            "reclank.rotation.order": "wht32-stride1-first"}


def meta_get(meta, key, default=None):
    """meta[key] of a reclank key, or of its old name (np_gemma.*): files
    that the converters wrote before the rename keep the old names."""
    if key in meta:
        return meta[key]
    if key.startswith("reclank."):
        return meta.get("np_gemma." + key[len("reclank."):], default)
    return default


def tensor_bytes(dims, t):
    """The bytes of a tensor of dims (ggml order) and type t."""
    if 70 < t <= 78:
        # an EXL3 MUL1 matrix (KQ_E3_BASE + K, formats/exl3.py): the trellis
        # (K bits a weight), suh and svh, for each matrix of a stack
        k, n = int(dims[0]), int(dims[1])
        return (k * n * (t - 70) // 8 + 2 * (k + n)) * int(np.prod(dims[2:]))
    if t in _ROW_BYTES:
        return _ROW_BYTES[t](int(dims[0])) * int(np.prod(dims[1:]))
    bv, bb = _BLOCK[t]
    return int(np.prod(dims)) // bv * bb


def write_gguf(path, meta, tensors, align=32, progress=None):
    """Write a GGUF file (version 3). meta is a list of (key, value).
    tensors is a list of (name, dims (ggml order), type, make): make() gives
    the data (a NumPy array, or a list or a generator of arrays written in
    turn) when the
    writer comes to the tensor, so one tensor at a time is in memory."""
    meta = list(meta) + [("general.alignment", align)]
    infos, off = [], 0
    for name, dims, t, _make in tensors:
        infos.append((name, dims, t, off))
        off += (tensor_bytes(dims, t) + align - 1) // align * align
    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensors), len(meta)))
        for k, v in meta:
            _w_string(f, k)
            if k == "general.alignment":
                f.write(struct.pack("<II", 4, int(v)))
            else:
                _w_value(f, v)
        for name, dims, t, o in infos:
            _w_string(f, name)
            f.write(struct.pack("<I", len(dims)))
            f.write(struct.pack("<%dQ" % len(dims), *[int(d) for d in dims]))
            f.write(struct.pack("<IQ", t, o))
        pad = (-f.tell()) % align
        f.write(b"\0" * pad)
        base = f.tell()
        for (name, dims, t, make), (_n, _d, _t, o) in zip(tensors, infos):
            assert f.tell() == base + o, name
            data = make()
            parts = data if isinstance(data, (list, types.GeneratorType)) else [data]
            n = 0
            for a in parts:
                b = memoryview(np.ascontiguousarray(a)).cast("B")
                f.write(b)
                n += len(b)
            if n != tensor_bytes(dims, t):
                raise ValueError("%s: %d bytes, not %d" % (name, n, tensor_bytes(dims, t)))
            f.write(b"\0" * ((-n) % align))
            if progress is not None:
                progress(name, n)

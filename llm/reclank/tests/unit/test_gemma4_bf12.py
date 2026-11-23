"""A BF12 file of the Gemma 4 12B (scripts/convert_gemma4_bf12.py) on a small file of its names: the GGUF
reader's decode of BF12 (get, get_rows, get_bf16: the bfloat16 values as stored), the model's matrices
as KQMat (gemma4/model.py: views of the file, kq_linear on the CPU, the token rows), and the GPU step's
fusion rule (gpu._fuse_kq: no GP_KQ_MULTI of BF12 rows without the tensor cores). With a CUDA device:
the head (rc_gpu_bf12_head, the soft cap), the token rows (rc_gpu_embed_bf12_rows) and the products of
a step, a small group and a large group (GP_KQ_LINEAR: k_kq_linear_bf12, _r, k_kq_gemm_f's BF12 decoder;
with the tensor cores the large group's split kernels) against float64 of the stored values."""
import numpy as np
import pytest

from reclank.backends.cpu import cops
from reclank.core import ops
from reclank.formats.gguf import BF12, F32, GGUF, write_gguf
from reclank.models.gemma4 import model as M

HIDDEN, ROWS, VOCAB = 64, 96, 48
P = "model.language_model."


def _bf16(rng, shape, scale=0.05):
    """bfloat16 bits of normal values (rounded to nearest)."""
    return ops.to_bf16((rng.standard_normal(shape) * scale).astype(np.float32))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    rng = np.random.default_rng(0)
    up = _bf16(rng, (ROWS, HIDDEN))
    emb = _bf16(rng, (VOCAB, HIDDEN), 1.0)
    norm = rng.standard_normal(HIDDEN).astype(np.float32)
    data = {"blk.0.ffn_up.weight": cops.kq_bf16_to_bf12(up, HIDDEN)[0].reshape(-1),
            "token_embd.weight": cops.kq_bf16_to_bf12(emb, HIDDEN)[0].reshape(-1),
            "blk.0.attn_norm.weight": norm}
    tensors = [("blk.0.ffn_up.weight", (HIDDEN, ROWS), BF12), ("token_embd.weight", (HIDDEN, VOCAB), BF12),
               ("blk.0.attn_norm.weight", (HIDDEN,), F32)]
    meta = [("general.architecture", "gemma4"), ("gemma4.block_count", 1), ("gemma4.embedding_length", HIDDEN)]
    path = str(tmp_path_factory.mktemp("g12") / "tiny-bf12.gguf")
    write_gguf(path, meta, [(n, d, t, (lambda n=n: data[n])) for n, d, t in tensors])
    return GGUF(path, stage=False), up, emb


def test_reader_decodes_bf12(tiny):
    g, up, emb = tiny
    name = P + "layers.0.mlp.up_proj.weight"
    assert g.dtype(name) == "BF12"
    assert np.array_equal(g.get(name), ops.bf16_to_f32(up))
    assert np.array_equal(g.get_bf16(name), up)
    assert np.array_equal(g.get_rows(P + "embed_tokens.weight", 5, 9), ops.bf16_to_f32(emb[5:9]))


def test_model_keeps_kqmat(tiny):
    g, up, emb = tiny
    m = M.Model.__new__(M.Model)
    m.st = g
    k = m._kq_src(P + "layers.0.mlp.up_proj.weight")
    assert isinstance(k, M.KQMat) and (k.rows, k.cols, k.type) == (ROWS, HIDDEN, BF12)
    assert k.data.base is not None                 # (a view of the file, no copy)
    assert m._kq_src(P + "layers.0.input_layernorm.weight") is None
    x = np.random.default_rng(1).standard_normal((3, HIDDEN)).astype(np.float32)
    ref = x.astype(np.float64) @ ops.bf16_to_f32(up).astype(np.float64).T
    assert np.abs(M.kq_linear(x, k) - ref).max() < 1e-5 * np.abs(ref).max()
    e = m._kq_src(P + "embed_tokens.weight")
    ids = np.array([0, 7, 47])
    assert np.array_equal(cops.kq_rows(e.data, e.type, e.cols, ids), ops.bf16_to_f32(emb[ids]))


def test_no_multi_of_bf12_without_tc(monkeypatch):
    from reclank.ir import program as P_
    from reclank.models.gemma4 import gpu
    x = np.zeros((1, HIDDEN), np.float32)

    def recs(type_):
        out = []
        for _ in range(3):
            o = np.zeros((1, ROWS), np.float32)
            out.append((P_.KQ_LINEAR, [None, None, None, ("x", x.ctypes.data), None, (P_.T_INT, type_),
                                       (P_.T_INT, ROWS), (P_.T_INT, HIDDEN), (P_.T_INT, 1), o]))
        return out

    class Prog:
        def finish(self):
            return self

    for tc, type_, multi in ((False, BF12, 0), (True, BF12, 1), (False, 2, 1)):
        monkeypatch.setattr(gpu, "has_tc", lambda tc=tc: tc)
        p = Prog()
        p.recs = recs(type_)
        ops_ = [r[0] for r in gpu._fuse_kq(p).recs]
        assert ops_.count(P_.KQ_MULTI) == multi, (tc, type_, ops_)


def _cuda():
    try:
        from reclank.backends.cuda import runtime as R
        R.lib()
        return R
    except Exception:       # (no CUDA device or library here)
        return None


R = _cuda()


@pytest.mark.skipif(R is None, reason="no CUDA device")
def test_gpu_head_and_rows():
    rng = np.random.default_rng(2)
    rows, cols, cap = 1000, 3840, 30.0
    w16 = _bf16(rng, (rows, cols))
    w = np.ascontiguousarray(cops.kq_bf16_to_bf12(w16, cols)[0].reshape(-1))
    wf = ops.bf16_to_f32(w16).astype(np.float64)
    L = R.lib()
    dw = R.Buffer(w.nbytes)
    dw.upload(w)
    for nx in (1, 3, 8, 16):
        x = rng.standard_normal((nx, cols)).astype(np.float32)
        dx, do = R.Buffer(x.nbytes), R.Buffer(4 * nx * rows)
        dx.upload(x)
        R._check(L.rc_gpu_bf12_head(dw.ptr, dx.ptr, do.ptr, rows, cols, cap, nx))
        out = np.empty((nx, rows), np.float32)
        do.download(out)
        ref = cap * np.tanh(x.astype(np.float64) @ wf.T / cap)
        assert np.abs(out - ref).max() < 1e-4, nx
    ids = np.array([3, -1, 999, 0], np.int32)
    di, de = R.Buffer(ids.nbytes), R.Buffer(4 * len(ids) * cols)
    di.upload(ids)
    R._check(L.rc_gpu_embed_bf12_rows(dw.ptr, di.ptr, de.ptr, len(ids), cols, np.float32(0.5)))
    got = np.empty((len(ids), cols), np.float32)
    de.download(got)
    want = ops.bf16_to_f32(w16[np.maximum(ids, 0)]) * np.float32(0.5)
    want[1] = 0
    assert np.array_equal(got, want)


@pytest.mark.skipif(R is None, reason="no CUDA device")
def test_gpu_products():
    """GP_KQ_LINEAR of BF12 rows for 1, 4 and 300 tokens (a step, a verify group, a prompt group)."""
    from reclank.ir import program as P_
    from reclank.backends.cuda.runtime import GPUProgram
    rng = np.random.default_rng(3)
    rows, cols = 2048, 15360
    w16 = _bf16(rng, (rows, cols))
    w = np.ascontiguousarray(cops.kq_bf16_to_bf12(w16, cols)[0].reshape(-1))
    wf = ops.bf16_to_f32(w16).astype(np.float64)
    for t in (1, 4, 300):
        p = P_.Program()
        x = rng.standard_normal((t, cols)).astype(np.float32)
        out = np.zeros((t, rows), np.float32)
        p.names.update(x=x, out=out)
        xq = (np.zeros((t, cols), np.int8), np.zeros((t, cols // 32), np.float32), np.zeros((t, cols // 16), np.float32))
        p.emit(P_.KQ_LINEAR, *xq, x, w, BF12, rows, cols, t, out)
        p = p.finish()
        g = GPUProgram(p, graph=False)
        g.run()
        got = np.empty_like(out)
        g.mirror.buffer_of(p.names["out"]).download(got)
        ref = x.astype(np.float64) @ wf.T
        err = np.abs(got - ref).max() / np.abs(ref).max()
        # a large group on the tensor cores (the 3090: x as two bfloat16 planes) 4.5e-5; float32 (Pascal) and
        # the steps and small groups below 2e-5
        bound = 1e-4 if t > 8 and R.has_tc() else 2e-5
        assert err < bound, (t, err, bound)
        g.close()


@pytest.mark.skipif(R is None, reason="no CUDA device")
@pytest.mark.parametrize("cols", [64, 128, 256])
def test_gpu_short_rows(cols):
    """GP_KQ_LINEAR of BF12 rows of fewer than 512 columns (bf12_lanes: several rows a warp; Inkling's
    message gates' 2304 x 64): against float64, and a token among 4 gets the bits of the token alone (a
    verify group's rows those of a step)."""
    from reclank.ir import program as P_
    from reclank.backends.cuda.runtime import GPUProgram
    rng = np.random.default_rng(4)
    rows = 2304
    w16 = _bf16(rng, (rows, cols))
    w = np.ascontiguousarray(cops.kq_bf16_to_bf12(w16, cols)[0].reshape(-1))
    wf = ops.bf16_to_f32(w16).astype(np.float64)
    x = rng.standard_normal((4, cols)).astype(np.float32)
    got = {}
    for t in (1, 4):
        p = P_.Program()
        xt = np.ascontiguousarray(x[:t])
        out = np.zeros((t, rows), np.float32)
        p.names.update(x=xt, out=out)
        xq = (np.zeros((t, cols), np.int8), np.zeros((t, cols // 32), np.float32), np.zeros((t, cols // 16), np.float32))
        p.emit(P_.KQ_LINEAR, *xq, xt, w, BF12, rows, cols, t, out)
        p = p.finish()
        g = GPUProgram(p, graph=False)
        g.run()
        got[t] = np.empty_like(out)
        g.mirror.buffer_of(p.names["out"]).download(got[t])
        g.close()
        ref = xt.astype(np.float64) @ wf.T
        assert np.abs(got[t] - ref).max() / np.abs(ref).max() < 1e-5, (cols, t)
    assert np.array_equal(got[1][0].view(np.uint32), got[4][0].view(np.uint32)), cols

"""Nemotron-Labs-Sigma's block sampler (reclank/models/sigma/sampler.py) with a stand-in engine."""
import math

import numpy as np

from reclank.models.sigma import sampler as S
from reclank.models.sigma.model import Diffusion, gamma_embed


class _Cfg:
    ed, H, vocab = 4, 8, 32
    selfcond = prior = time_cond = True


class _W:
    """The diffusion's small tensors (random, fixed)."""

    def __init__(self):
        r = np.random.default_rng(0)
        self.t = {"replaid_embedding_matrix.matrix": r.standard_normal((_Cfg.vocab, _Cfg.ed)).astype(np.float32),
                  "replaid_input_linear.weight": r.standard_normal((_Cfg.H, _Cfg.ed)).astype(np.float32),
                  "replaid_selfcond_linear.weight": r.standard_normal((_Cfg.H, _Cfg.ed)).astype(np.float32),
                  "replaid_gamma_linear.weight": r.standard_normal((_Cfg.H, 64)).astype(np.float32),
                  "gamma_bounds.endpoint_values": np.array([-5.0, 5.0], np.float32)}

    def get(self, name):
        return self.t[name]

    def names(self):
        return list(self.t)


class _Eng:
    """An engine whose clean estimate is the table row of want[i] at row i: DDIM lands on it."""

    def __init__(self, want, B):
        self.diff = Diffusion(_W(), _Cfg())
        self.want = np.asarray(want)
        self.B = B
        self.n = 0
        self.encoded = []
        self.calls = []

    def encode(self, ids, want_hidden=False):
        self.encoded.append(list(ids))
        self.n += len(ids)

    def denoise(self, h, h_u, prior, want_logits=False):
        self.calls.append(h_u is not None)
        k = len(self.encoded) - 1                       # the block: the encodes after the prompt's
        ids = self.want[k * self.B:(k + 1) * self.B]
        mean = self.diff.E[ids].astype(np.float32)
        return dict(am=ids.astype(np.int32), mean=mean, mean_u=mean * np.float32(0.5) if h_u is not None else None)


def test_card_settings():
    assert (S.card_settings(32).guidance, S.card_settings(32).score_temp) == (3.0, 0.3)
    assert (S.card_settings(8).guidance, S.card_settings(8).score_temp) == (3.0, 0.6)
    assert (S.card_settings(4).guidance, S.card_settings(4).score_temp) == (2.0, 0.8)
    assert S.card_settings(64).score_temp == 0.2


def test_blocks_encode_and_end():
    B = 4
    want = [5, 6, 7, 8, 9, 2, 10, 11, 12, 13, 14, 15]       # an end token (2) in the second block
    eng = _Eng(want, B)
    s = S.Settings(steps=3, block=B, eos=(2,))
    st = S.Stats()
    out = list(S.generate_iter(eng, [1, 3], 100, s, rng=np.random.default_rng(0), stats=st))
    assert out == [[5, 6, 7, 8], [9, 2]]
    # the prompt, then the first block (the last is not encoded)
    assert eng.encoded == [[1, 3], [5, 6, 7, 8]]
    # each block: steps guided passes and an unguided last one
    assert eng.calls == [True, True, True, False] * 2
    assert st.passes == 2 * (3 * 2 + 1) and st.tokens == 6


def test_max_tokens_cuts_a_block():
    eng = _Eng(list(range(20, 40)), 4)
    out = S.generate(eng, [1], 6, S.Settings(steps=2, block=4, eos=()), rng=np.random.default_rng(0))
    assert out == [20, 21, 22, 23, 24, 25]


def test_ddim_step_and_grid():
    d = Diffusion(_W(), _Cfg())
    g = d.grid(4)
    assert g[0] == d.gamma1 and g[-1] == d.gamma0 and len(g) == 5
    r = np.random.default_rng(1)
    z, x = r.standard_normal((3, 4)), r.standard_normal((3, 4))
    gt, gs = 2.0, 1.0
    sig = lambda v: 1 / (1 + math.exp(-v))  # noqa: E731
    at, st = math.sqrt(sig(-gt)), math.sqrt(sig(gt))
    eps = (z - at * x) / st
    want = math.sqrt(sig(-gs)) * x + math.sqrt(sig(gs)) * eps
    assert np.allclose(d.step(z, x, gt, gs, "ddim", 1.0), want)
    # a score temperature of t: eps / t, and x from it
    eps2 = eps / 0.5
    x2 = (z - st * eps2) / at
    want2 = math.sqrt(sig(-gs)) * x2 + math.sqrt(sig(gs)) * eps2
    assert np.allclose(d.step(z, x, gt, gs, "ddim", 0.5), want2)


def test_inputs_selfcond_only_in_the_conditional_rows():
    d = Diffusion(_W(), _Cfg())
    z = np.random.default_rng(2).standard_normal((3, 4))
    h0, hu0 = d.inputs(z, 1.5, None)
    assert np.array_equal(h0, hu0)
    sc = np.ones((3, 4), np.float32)
    h1, hu1 = d.inputs(z, 1.5, sc)
    assert np.array_equal(hu1, hu0)
    assert np.allclose(h1 - h0, (sc * 2.0) @ d.w_sc.T, atol=1e-5)
    e = gamma_embed(np.array([0.0]))
    assert np.allclose(e[0, :32], 0.0) and np.allclose(e[0, 32:], 1.0)


def test_parse_output_think_and_ends():
    from reclank.models.sigma.engine import SigmaEngine
    eng = SigmaEngine.__new__(SigmaEngine)
    p = eng.parse_output("<think>\nadd 10% and 5%\n</think>\n36<|im_end|>")
    assert p["reasoning"] == "add 10% and 5%" and p["content"] == "36"
    p = eng.parse_output("<think></think>36</s>")
    assert p["reasoning"] == "" and p["content"] == "36"
    p = eng.parse_output("<think>\nstill thinking")       # (cut inside the thought)
    assert p["reasoning"] == "still thinking" and p["content"] == ""
    p = eng.parse_output("\nthe answer, the thought left open<|im_end|>")    # (no open_channel)
    assert p["reasoning"] == "" and p["content"] == "\nthe answer, the thought left open"
    assert eng.parse_output("plain<SPECIAL_11>")["content"] == "plain"

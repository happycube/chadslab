"""The block sampler of Nemotron-Labs-Sigma (the checkpoint's generate), over an engine.

The engine (model.SigmaRef, gpu.SigmaGPU) gives:

    diff                 model.Diffusion (the inputs, the prior, the grid, the transitions)
    n                    the positions the cache holds
    encode(ids)          the committed ids at the end of the cache
    denoise(h, h_u, prior) -> {"am", "mean", "mean_u"}

A block of B tokens: z ~ N(0, 1) (B x 16, float64). Each of steps + 1 evaluations at the gamma of
the grid (noisy to clean) runs the conditional pass (the cache and the block) and, with guidance
w != 1, the unconditional one (the block alone, no self-conditioning). The estimate of the clean
latent is mean_u + w (mean - mean_u); the self-conditioning of the next evaluation is the
conditional mean alone. The last evaluation's conditional argmax is the block's tokens; it needs
no unconditional pass (the reference runs one and does not use it). Then the block goes into the
cache (encode) and the next block starts.

The checkpoint's generate has no end token: it fills max_new_tokens. Here a block that holds an
end token (eos) ends the answer there.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

SAMPLERS = ("ddim", "ddpm", "fresh_x0")
SCHEDULES = ("log_snr", "edm_sigma")


@dataclass
class Settings:
    """The model card's recommended settings (DDIM-32 on the log-SNR grid, guidance 3, score
    temperature 0.3, blocks of 32)."""
    steps: int = 32
    block: int = 32
    sampler: str = "ddim"
    schedule: str = "log_snr"
    guidance: float = 3.0
    score_temp: float = 0.3
    rho: float = 7.0
    eos: tuple = (2,)

    def check(self):
        assert self.sampler in SAMPLERS, self.sampler
        assert self.schedule in SCHEDULES, self.schedule
        assert self.steps >= 1 and self.block >= 1
        return self


# The model card's table: the guidance and the score temperature of a step count (both sizes,
# base and instruct; DDIM, the log-SNR grid, blocks of 32)
CARD = {32: (3.0, 0.3), 16: (3.0, 0.4), 8: (3.0, 0.6), 4: (2.0, 0.8)}


def card_settings(steps=32, **kw):
    """Settings of the model card's table for a step count (the nearest row at or above it; 0.2 at
    64 steps or more, as the reference's docstring gives)."""
    if steps >= 64:
        g, t = 3.0, 0.2
    else:
        row = min((k for k in CARD if k >= steps), default=32)
        g, t = CARD[row]
    s = Settings(steps=steps, guidance=g, score_temp=t)
    for k, v in kw.items():
        if v is not None:
            setattr(s, k, v)
    return s.check()


@dataclass
class Stats:
    blocks: int = 0
    passes: int = 0          # backbone passes over a block (conditional and unconditional each one)
    tokens: int = 0
    seconds: float = 0.0
    per_block: list = field(default_factory=list)


def denoise_block(eng, s, grid, noise, stats=None):
    """One block: return its B token ids (int32)."""
    diff = eng.diff
    B, ed = s.block, diff.cfg.ed
    z = noise((B, ed))
    sc = None
    w = float(s.guidance)
    for i in range(s.steps + 1):
        g = float(grid[i])
        last = i == s.steps
        guided = w != 1.0 and not last
        h, h_u = diff.inputs(z, g, sc)
        r = eng.denoise(h, h_u if guided else None, diff.prior(z, g))
        if stats is not None:
            stats.passes += 2 if guided else 1
        if last:
            return np.asarray(r["am"], np.int32)
        mean = np.asarray(r["mean"], np.float32)
        x = mean if not guided else (r["mean_u"] + np.float32(w) * (mean - r["mean_u"])).astype(np.float32)
        sc = mean
        nz = noise((B, ed)) if s.sampler in ("ddpm", "fresh_x0") else None
        z = diff.step(z, x, g, float(grid[i + 1]), s.sampler, s.score_temp, nz)
    raise AssertionError("unreachable")


def generate_iter(eng, prompt_ids, max_new, s, rng=None, noise=None, stats=None):
    """Yield the answer's tokens a block at a time (a list each). The prompt's ids past the cache's
    n are encoded first (the engine keeps the ones it holds). noise((rows, cols)) gives standard
    normal float64 values (default rng's: the block's start, and each step of ddpm)."""
    s.check()
    if noise is None:
        rng = rng if rng is not None else np.random.default_rng()
        noise = lambda shape: rng.standard_normal(shape)  # noqa: E731
    stats = stats if stats is not None else Stats()
    prompt_ids = [int(v) for v in prompt_ids]
    if len(prompt_ids) > eng.n:
        eng.encode(prompt_ids[eng.n:])
    grid = eng.diff.grid(s.steps, s.schedule, s.rho)
    eos = set(int(v) for v in s.eos)
    done = 0
    while done < max_new:
        t0 = time.time()
        toks = [int(v) for v in denoise_block(eng, s, grid, noise, stats)]
        stats.blocks += 1
        take = min(len(toks), max_new - done)
        end = next((j for j in range(take) if toks[j] in eos), None)
        out = toks[:take if end is None else end + 1]
        done += len(out)
        stats.tokens += len(out)
        stats.seconds += time.time() - t0
        stats.per_block.append(time.time() - t0)
        yield out
        if end is not None or done >= max_new:
            return
        # the block is committed: its keys and values into the cache
        eng.encode(toks)


def generate(eng, prompt_ids, max_new, s, rng=None, noise=None, stats=None):
    out = []
    for part in generate_iter(eng, prompt_ids, max_new, s, rng=rng, noise=noise, stats=stats):
        out.extend(part)
    return out

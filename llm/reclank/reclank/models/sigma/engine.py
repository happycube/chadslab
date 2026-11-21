"""Nemotron-Labs-Sigma in the server (reclank/models/base.py; docs/SIGMA_PLAN.md, phases S3, S4): a
checkpoint directory (config.json model_type nemotron_labs_sigma) on the GPU (gpu.SigmaGPU) or, with
--backend cpu (auto: the GPU when there is one), on the CPU (cpu.SigmaCPU).

The answer streams a block (32 tokens; --sigma-block N: N) at a time. The diffusion sampler takes the place of the
request's temperature, top_k and top_p; a request may set (chat or completion):

    diffusion_steps    the denoising steps of a block (default 32); the guidance and the score
                       temperature follow the model card's table for the count (sampler.CARD)
    guidance_scale     classifier-free guidance (1: off, half the passes)
    score_temp         the score temperature
    diffusion_sampler  ddim (default), ddpm
    seed               the noise (core/sampling.py Sampler.rng)

The base checkpoint is not an assistant (the model card): its chat template (tokenizer_config.json:
<SPECIAL_10>System ... <SPECIAL_11>User ... <SPECIAL_11>Assistant) is an older instruct format; a
prompt starts with <s> (the tokenizer's post-processor). An answer ends at </s>, or in a chat at
<SPECIAL_11> (the next turn's marker); the checkpoint's own generate has no end token.

The instruct checkpoint (-instruct) is ChatML: ids 10-17 are <|im_start|> <|im_end|> <think> </think>
<tool_call> </tool_call> <tool_response> </tool_response> (11 is the same id as the base's
<SPECIAL_11>), no <s> (add_bos_token false), the end <|im_end|> (generation_config.json). Its template
ends the prompt with "<think></think>" (thinking off, the card's example and the default here) or
with "<think>\n" (a request's thinking or chat_template_kwargs.enable_thinking). With the thought
open, the checkpoint writes its answer there and ends the turn at <|im_end|> without </think> (the
same in transformers), so the answer's text is content, and a </think> (if one comes) splits the
reasoning before it from the content.

The cache keeps the last request's positions: a prompt that starts with them reads only the rest.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from reclank.core.messages import content_text, has_media
from reclank.models.base import Engine
from reclank.models.sigma import sampler as S

FAMILY = "sigma"
MODEL_TYPES = ("nemotron_labs_sigma",)
BOS, EOS, TURN = 1, 2, 11       # <s>, </s>, <SPECIAL_11> (the instruct's <|im_end|>)
THINK = "<think>"


def detect(meta):
    return meta.get("model_type") in MODEL_TYPES


class SigmaPrompt(list):
    """The prompt's ids and the request's fields (options: the server sets it)."""
    options = None
    chat = False


class SigmaEngine(Engine):
    family = FAMILY

    def __init__(self, model, tokenizer, settings, max_context):
        self.model = model
        self.tokenizer = tokenizer
        self.s = settings
        self.max_context = max_context
        self.last_text = None

    def release_device(self):
        self.model.release_device()

    def reload_device(self):
        self.model.reload_device()

    def think_level(self, req, default):
        if not self.tokenizer.chatml:
            return None
        from reclank.models.qwen.chat import thinking_of
        return thinking_of(req, default)

    def think_off(self):
        return None

    def _bos(self):
        return [BOS] if self.tokenizer.add_bos else []

    # (no open_channel: with the thought left open the checkpoint writes its answer there and ends
    # the turn without </think>, in transformers too; read as a thought, that answer was all
    # reasoning and no content. So the text is content until a </think>.)

    def prompt_ids(self, messages, level, tools=None, preserve=None, source=None):
        if tools:
            raise ValueError("Nemotron-Labs-Sigma takes no tools")
        msgs = []
        for m in messages:
            c = m.get("content")
            if has_media(c):
                raise ValueError("Nemotron-Labs-Sigma takes text only")
            msgs.append({"role": m.get("role", "user"), "content": content_text(c)})
        text = self.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=bool(level))
        self.last_text = text
        out = SigmaPrompt(self._bos() + list(self.tokenizer.encode(text)))
        out.chat = True
        return out

    def completion_ids(self, prompt):
        self.last_text = prompt
        return SigmaPrompt(self._bos() + list(self.tokenizer.encode(prompt)))

    def stop_ids(self):
        return {EOS} | set(self.tokenizer.eos)

    def parse_output(self, text):
        body = str(text)
        for end in ("</s>", "<SPECIAL_11>", "<|im_end|>"):
            if body.endswith(end):
                body = body[:-len(end)]
        reasoning = ""
        if "</think>" in body:
            reasoning, body = body.split("</think>", 1)
            reasoning = reasoning.split(THINK, 1)[-1].strip()
            body = body.lstrip("\n")
        elif body.lstrip().startswith(THINK):
            reasoning, body = body.lstrip()[len(THINK):].strip(), ""      # (cut inside the thought)
        return {"reasoning": reasoning, "content": body, "tool_calls": [], "pending": ""}

    def turn_fields(self, rec):
        return {"prompt_text": self.last_text}

    def settings(self, req):
        """The sampler's settings of a request (the module's docstring). A distilled checkpoint keeps
        its own (its fixed step count)."""
        if self.model.cfg.native:
            return S.Settings(**self.s.__dict__).check()
        steps = req.get("diffusion_steps")
        s = S.card_settings(int(steps), block=self.s.block) if steps is not None else S.Settings(**self.s.__dict__)
        if req.get("guidance_scale") is not None:
            s.guidance = float(req["guidance_scale"])
        if req.get("score_temp") is not None:
            s.score_temp = float(req["score_temp"])
        if req.get("diffusion_sampler") is not None:
            s.sampler = str(req["diffusion_sampler"])
            if s.sampler not in ("ddim", "ddpm"):
                raise ValueError("diffusion_sampler: ddim or ddpm")
        return s.check()

    def generate(self, prompt_ids, max_tokens, sampler, eos_ids):
        """Yield the answer's tokens, a block at a time."""
        m = self.model
        req = getattr(prompt_ids, "options", None) or {}
        s = self.settings(req)
        eos = {EOS} | set(self.tokenizer.eos) | set(int(v) for v in (eos_ids or ()))
        if getattr(prompt_ids, "chat", False):
            eos.add(TURN)
        s.eos = tuple(sorted(eos))
        ids = [int(v) for v in prompt_ids]
        room = m.max_len - len(ids) - s.block
        if room <= 0:
            raise ValueError("the prompt (%d tokens) leaves no room in the context of %d" % (len(ids), m.max_len))
        max_tokens = max(1, min(int(max_tokens), room))
        held = m.reuse(ids)
        self.last_cached = held
        rng = getattr(sampler, "rng", None) or np.random.default_rng()
        st = S.Stats()
        t0 = time.time()
        try:
            for part in S.generate_iter(m, ids, max_tokens, s, rng=rng, stats=st):
                for tok in part:
                    yield int(tok)
        finally:
            t = time.time() - t0
            print("[reclank] sigma: prompt %d tokens (%d from the cache); %d tokens in %.1f s (%.1f tok/s), "
                  "%d blocks, %d passes (%s-%d, guidance %g, score temp %g)" % (
                      len(ids), held, st.tokens, t, st.tokens / max(t, 1e-9), st.blocks, st.passes, s.sampler,
                      s.steps, s.guidance, s.score_temp), file=sys.stderr, flush=True)


class SigmaTok:
    """QwenTokenizer (the byte-level BPE of tokenizer.json; the same ids as the tokenizers library)
    with the chat template of tokenizer_config.json."""

    def __init__(self, path, template=None):
        import jinja2
        from reclank.models.qwen.tokenizer import QwenTokenizer
        self.t = QwenTokenizer(path)
        d = os.path.dirname(os.path.abspath(path))
        tc = _json(os.path.join(d, "tokenizer_config.json"))
        gc = _json(os.path.join(d, "generation_config.json"))
        self.add_bos = bool(tc.get("add_bos_token", True))
        e = gc.get("eos_token_id", EOS)
        self.eos = [int(v) for v in (e if isinstance(e, list) else [e])]
        self.stop_ids = sorted({EOS} | set(self.eos))
        self.chatml = "<|im_start|>" in self.t.special
        if template is None:
            template = tc.get("chat_template")
        else:
            template = open(template, encoding="utf-8").read()
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
        self.template = env.from_string(template) if template else None

    def encode(self, text):
        return self.t.encode(text)

    def decode(self, ids, skip_special_tokens=False):
        ids = [int(i) for i in ids]
        if skip_special_tokens:
            ids = [i for i in ids if self.t.id_to_token.get(i) not in self.t.special]
        return self.t.decode(ids)

    def apply_chat_template(self, messages, add_generation_prompt=True, enable_thinking=False):
        if self.template is None:
            raise ValueError("the tokenizer has no chat template")
        return self.template.render(messages=messages, add_generation_prompt=add_generation_prompt,
                                    enable_thinking=enable_thinking)


def _json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def load(opts, meta=None, worker=None):
    """The engine of a checkpoint directory: (engine, the defaults of the Backend)."""
    d = os.path.abspath(opts.model)
    # the trained length by default (config.json: the base 4096, the instruct 8192)
    ctx = int(opts.ctx or _json(os.path.join(d, "config.json")).get("max_position_embeddings", 4096))
    backend = getattr(opts, "backend", "auto") or "auto"
    if backend == "auto":
        # the GPU when there is one (the CPU's passes take seconds)
        try:
            from reclank.backends.cuda.gpumm import mem_info
            backend = "cuda" if mem_info()[1] > 0 else "cpu"
        except Exception:
            backend = "cpu"
    if backend == "cpu":
        from reclank.models.sigma.cpu import SigmaCPU as Model
    else:
        from reclank.models.sigma.gpu import SigmaGPU as Model
    cfg = _json(os.path.join(d, "config.json"))
    block = int(getattr(opts, "sigma_block", None) or cfg.get("block_size", 32))
    if cfg.get("native_family") and block != int(cfg.get("block_size", 32)):
        # a distilled checkpoint's contract is its own block (the checkpoint's generate)
        print("sigma: --sigma-block %d ignored: a distilled checkpoint takes its block_size" % block, flush=True)
        block = int(cfg.get("block_size", 32))
    if block > int(cfg.get("block_size", 32)):
        # (docs/SIGMA_PLAN.md, Block length: from 64 tokens long answers fall into one word repeated; 512 in
        # transformers too)
        print("sigma: blocks of %d tokens, past the trained %d: long answers can fall into one word repeated"
              % (block, int(cfg.get("block_size", 32))), flush=True)
    m = Model(d, max_len=ctx, block=block)
    tok = SigmaTok(opts.tokenizer or os.path.join(d, "tokenizer.json"), getattr(opts, "template", None))
    s = S.card_settings(32, block=block)
    if m.cfg.native:
        # a distilled (Phased DMD) checkpoint: its own step count and sampler, no guidance
        s = S.Settings(steps=int(m.cfg.native_nfe), block=block, sampler="fresh_x0", guidance=1.0,
                       score_temp=1.0).check()
    eng = SigmaEngine(m, tok, s, ctx)
    t0 = time.time()
    m.reset()
    for _ in S.generate_iter(m, ([BOS] if tok.add_bos else []) + tok.encode("Hello."), 1, s,
                             rng=np.random.default_rng(0)):
        pass
    m.reset()
    print("sigma %s: ready in %.0f s (the programs built); a context of %d positions; blocks of %d; %s-%d, "
          "guidance %g, score temp %g" % (m.DEVICE, time.time() - t0, ctx, block, s.sampler, s.steps, s.guidance,
                                          s.score_temp), flush=True)
    defaults = {"max_tokens": 512, "temperature": 1.0, "top_k": None, "top_p": None,
                "model_id": os.path.basename(d.rstrip("/")).lower(), "thinking": None}
    return eng, defaults

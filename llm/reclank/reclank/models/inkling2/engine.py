"""The server's interface to Inkling 2 Mini (models/base.py): detect and load. The engine is the Qwen engine
(models/qwen/engine.py: the contexts of the chats, the decode loop, the device's release) on Inkling2GPU,
with Inkling's template, think levels and parser (models/inkling2/chat.py).

    python -m server --model ~/models/Inkling-2-Mini --ctx 32768

The GPU only (the CPU forward of models/inkling2/model.py is a reference, not a server); text and images (the
vision tower on the GPU too: InklingEmbedder).
"""
from __future__ import annotations

import os
import time

import numpy as np

from reclank.models.inkling2.chat import InklingTok, effort_of, inkling_parse_output
from reclank.core.speculative import DeviceOp
from reclank.models.qwen.engine import QwenEngine, _device_up, newline_test

GPU_SAMPLE = os.environ.get("RECLANK_INK_GPU_SAMPLE", "1") != "0"

FAMILY = "inkling2"


def detect(meta):
    return meta.get("model_type") == "inkling2_loop"


class InklingEngine(QwenEngine):
    """QwenEngine on Inkling2GPU (no media) with Inkling's chat."""

    family = FAMILY

    def think_level(self, req, default):
        return effort_of(req, default)

    def _step(self, token, pos):
        """A decode step: its logits stay on the GPU (DevLogits; the sampler of the temperature alone or
        greedy takes its token there). RECLANK_INK_GPU_SAMPLE=0: the row on the host as before."""
        self.dev.step(token, pos)
        if GPU_SAMPLE:
            return self.dev.logits_dev()
        return np.asarray(self.dev.logits()).reshape(-1)

    def _step_co(self, token, pos):
        if not (self.coop and self.dev is not None):
            return self._step(token, pos)
        yield DeviceOp("run", [token], pos)
        if GPU_SAMPLE:
            return self.dev.logits_dev()
        return np.asarray(self.dev.logits()).reshape(-1)

    def prompt_ids(self, messages, level, tools=None, preserve=None, source=None):
        """The template's prompt: the arguments of the tool calls as dicts (_message), the special tokens in
        the text of the messages and the tools as text (_escaped: a pasted end of a message ends none). Each
        image (its placeholder <|unused_200054|>) becomes a token for each of its tiles, the span of its rows
        (InklingEmbedder: the vision tower's features) at their positions."""
        from reclank.encoders import media as MD
        from reclank.models.qwen.chat import _escaped, _message
        from reclank.models.qwen.engine import PromptIds
        msgs = [_message(m) for m in messages]
        parts = [p for m in msgs if isinstance(m.get("content"), list) for p in m["content"]
                 if isinstance(p, dict) and p.get("type") in ("image", "image_url", "input_image")]
        bad = [p.get("type") for m in msgs if isinstance(m.get("content"), list) for p in m["content"]
               if isinstance(p, dict) and p.get("type") not in (None, "text", "input_text", "image", "image_url",
                                                                 "input_image")]
        if bad:
            raise ValueError("inkling2 takes text and images, not %s" % bad[0])
        esc = self.tokenizer.real.escape
        msgs = _escaped(msgs, esc)
        text = self.tokenizer.apply_chat_template(msgs, tools=_escaped(tools, esc), effort=level)
        self.last_text = text
        ids = list(self.tokenizer.encode(text))
        if not parts:
            return ids
        if self.embedder is None:
            self.embedder = InklingEmbedder(self.model.path)
        items, _videos = self._media_items(parts, source)
        out, spans, it = [], [], iter(items)
        for t in ids:
            if t != IMAGE_TOKEN:
                out.append(t)
                continue
            m = next(it, None)
            if m is None:
                raise ValueError("the prompt has more image placeholders than images")
            spans.append(MD.Span(len(out), np.ascontiguousarray(m.rows, np.float32), False, m.kind, m.key, m.grid))
            out.extend([t] * m.rows.shape[0])
        if next(it, None) is not None:
            raise ValueError("more images than placeholders in the prompt")
        po = PromptIds(out)
        po.spans = spans
        self.last_media = [(sp.kind, sp.rows.shape[0], sp.key) for sp in spans]
        return po

    def parse_output(self, text):
        return inkling_parse_output(text)

    def _answer_cut(self, ids):
        """The start of the answer: the end of the prompt (the template writes no head of the answer; the model
        opens its messages itself)."""
        return len(ids)

    def _state(self):
        """The recurrent state (QwenEngine._state) and the sliding visits' rings of keys and values (not a row
        a position: a context's point keeps them whole, 2 x 2048 rows of each of the 40 visits)."""
        c = self.cache
        rings = [a for kv in c.kv.values() for a in kv if a.ndim == 3]
        return list(c.conv.values()) + list(c.state.values()) + rings


IMAGE_TOKEN = 200054      # <|unused_200054|>: the template's placeholder of an image (processor_config.json)


class InklingEmbedder:
    """The images of a prompt (QwenEngine._media_items' embedder): the image's bytes decoded (PIL), the processor
    and the vision tower (models/inkling2/vision.py: InklingVisionGPU, its matrices BF12 on the GPU, 0.12 s an
    image of 432 tokens; RECLANK_INK_VISION_GPU=0: InklingVision, float32 NumPy on the CPU, 20 s). image(data,
    budget): (features [tokens, 2304], (rows, columns)); an image of more than budget tiles (40 x 40 pixels each)
    is first scaled down (bicubic) to fit (the processor itself does not resize)."""

    def __init__(self, path):
        from reclank.models.inkling2.vision import InklingVision, InklingVisionGPU
        self.gpu = os.environ.get("RECLANK_INK_VISION_GPU", "1") != "0"
        self.v = InklingVisionGPU(path) if self.gpu else InklingVision(path)

    def image(self, data, budget):
        import io
        from PIL import Image
        img = Image.fromarray(data) if isinstance(data, np.ndarray) else Image.open(io.BytesIO(bytes(data)))
        # (the processor's: RGBA when the image has transparency, its alpha over a checkerboard; else RGB)
        alpha = img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info
        img = img.convert("RGBA" if alpha else "RGB")
        w, h = img.size
        tiles = -(-w // 40) * -(-h // 40)
        if budget and tiles > budget:
            f = (budget / tiles) ** 0.5
            while -(-int(w * f) // 40) * -(-int(h * f) // 40) > budget:
                f *= 0.98
            img = img.resize((max(1, int(w * f)), max(1, int(h * f))), Image.BICUBIC)
        pix, grid = self.v.preprocess(np.asarray(img))
        return self.v.forward(pix, grid), (grid[1], grid[2])


def load(opts, meta, worker=None):
    """Load Inkling 2 Mini with the server options (server/options.py), on the model thread. Return
    (engine, defaults)."""
    from reclank.models.inkling2.gpu import Inkling2GPU
    from reclank.models.inkling2.program import Inkling2Cache, Inkling2Prog
    np.seterr(over="ignore")
    if opts.backend == "cpu":
        raise SystemExit("Inkling 2 Mini: the GPU only (models/inkling2/model.py is the CPU reference)")
    if opts.mmproj:
        raise SystemExit("--mmproj: Inkling's vision tower is in its checkpoint; images need no --mmproj")
    path = os.path.abspath(os.path.expanduser(opts.model))
    tok = InklingTok(path)
    ctx = opts.ctx or 32768
    print("loading %s ..." % path, flush=True)
    t0 = time.time()
    # --mtp N (N > 0): the drafter (mtp.safetensors: DSpark with its Markov head, models/inkling2/dspark.py) drafts
    # up to N tokens a round. Off by default: the verify group's experts are mostly distinct (8 tokens of 8 of 128),
    # so a verify of 3 tokens costs ~1.7 steps; through the server at T = 1.0 with thinking, code +0-15%, prose -4%
    # (docs/INKLING2.md), and the longest context with every expert 131072 -> 114688.
    mtp = max(0, opts.mtp or 0)
    # --loops N: the passes of the loop's layers 6-17 (the checkpoint's 3: 48 visits; 6: 84, the decode and the
    # prompts ~1.7x the time, a larger cache a token: 56 KB against 32)
    loops = getattr(opts, "loops", None)
    try:
        model = Inkling2Prog(path, drafter=mtp > 0, passes=loops)
    except ValueError as e:
        raise SystemExit(str(e) + (" (--mtp off)" if mtp else ""))
    dev = Inkling2GPU(model, ctx=ctx)
    if not dev.resident:
        raise SystemExit("Inkling 2 Mini: %d of %d experts a layer fit on the GPU with a context of %d (resident "
                         "only): a smaller --ctx" % (dev.n_slots, dev.E, ctx))
    eng = InklingEngine(model, dev, tok, ctx, Inkling2Cache, contexts=getattr(opts, "contexts", 4),
                        contexts_gb=getattr(opts, "contexts_gb", 16.0))
    eng.worker = worker
    eng.think_budget = max(0, opts.think_budget)
    eng.wrap_left = max(0, opts.wrap_left)
    eng.crash_dir = opts.crash_dir
    eng.ends_line = newline_test(tok.decode)
    if mtp:
        from reclank.models.inkling2.gpu import InklingDraftGPU
        eng.dflash = InklingDraftGPU(dev)
    eng.mtp = min(mtp, model.cfg.dspark.block - 1) if mtp else 0
    from reclank.core.speculative import AdaptiveDrafts, mtp_stop
    eng.mtp_stop = mtp_stop(0.0)
    if eng.mtp and os.environ.get("RECLANK_MTP_ADAPT", "1") != "0":
        # each round 0 .. --mtp drafts, the count with the most tokens a second (AdaptiveDrafts: the acceptance of
        # the recent rounds, the measured time of each count; 0 a plain step: a text the drafter guesses badly costs
        # little). RECLANK_MTP_ADAPT=0: --mtp drafts every round.
        eng.mtp_adapt = AdaptiveDrafts(range(0, eng.mtp + 1), start=eng.mtp)
    eng._load = (opts, 1, "off")
    _device_up(eng)
    thinking = opts.thinking or "high"
    think = {"auto": "high", "on": "high"}.get(thinking, thinking)
    # generation_config.json of the model: temperature 1.0, no top-k nor top-p
    defaults = {"temperature": 1.0, "top_k": None, "top_p": 1.0, "max_tokens": 8192, "model_id": "inkling-2-mini",
                "thinking": None if think in ("off", "none", "no_think") else think}
    cfg = model.cfg
    print("ready in %.0f s: context %d, every expert on the GPU; %d passes of the loop (%d visits%s); thinking %s; "
          "drafter %s" % (time.time() - t0, ctx, cfg.passes, cfg.n_visits,
                          "" if cfg.passes == cfg.passes0 else ", the checkpoint's %d" % cfg.passes0,
                          defaults["thinking"] or "off",
                          ("0-%d drafts a round" if eng.mtp_adapt else "%d drafts") % eng.mtp if eng.mtp else "off"),
          flush=True)
    return eng, defaults

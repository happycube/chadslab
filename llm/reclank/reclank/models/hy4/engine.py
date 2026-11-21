"""The server's interface to Hy4-flash (models/base.py): detect and load. The engine is the Qwen engine
(models/qwen/engine.py: the contexts of the chats, the decode loop, the think guard, the device's
release) on Hy4GPU, with Hy4's template, think levels and parser (models/hy4/chat.py).

    python -m server --model ~/models/Hy4-flash-GGUF/Hy4-flash-Q4_K_M-00001-of-00002.gguf --ctx 32768

The sparse layers' indexer keeps 2048 keys of a long context; the programs are made for --ctx (the rope
tables, the pools of the indexer's scores). The GPU only (the CPU forward of models/hy4/model.py is a
reference, not a server).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

from reclank.models.hy4.chat import (HY_END, HY_MIDDLE, HY_START, THINK_CLOSE, WRAP_ANSWER, WRAP_THINK,
                                     Hy4Tok, effort_of, hy4_parse_output)
from reclank.models.hy4.model import ARCH
from reclank.models.qwen.engine import QwenEngine, _device_up, newline_test

FAMILY = "hy4"


def detect(meta):
    return meta.get("general.architecture") == ARCH


class Hy4Engine(QwenEngine):
    """QwenEngine on Hy4GPU (no media) with Hy4's chat; --mtp N: the MTP block's drafts (QwenEngine's
    _decode_mtp: speculative.QwenTarget and QwenMTPDrafter on Hy4GPU's verify, commit and mtp)."""

    family = FAMILY

    def think_level(self, req, default):
        return effort_of(req, default)

    def prompt_ids(self, messages, level, tools=None, preserve=None, source=None):
        """The template's prompt (as QwenEngine.prompt_ids, no media): the arguments of the tool calls
        as dicts (_message), the special tokens in the text of the messages and the tools as text
        (_escaped: a pasted end of a turn does not end one), the tools' schemas for the parser."""
        from reclank.models.qwen.chat import TOOLS, _escaped, _message
        TOOLS.clear()
        for tl in tools or ():
            f = tl.get("function", tl) if isinstance(tl, dict) else {}
            if f.get("name"):
                TOOLS[f["name"]] = (f.get("parameters") or {}).get("properties", {})
        esc = self.tokenizer.real.escape
        msgs = _escaped([_message(m) for m in messages], esc)
        text = self.tokenizer.apply_chat_template(msgs, tools=_escaped(tools, esc), effort=level,
                                                  preserve=preserve)
        self.last_text = text
        return list(self.tokenizer.encode(text))

    def parse_output(self, text):
        return hy4_parse_output(text)

    def _answer_cut(self, ids):
        """The position after the last opening of an assistant turn (the start of the answer: the next
        turn's template writes the earlier answers in its own form), or 0."""
        if self.answer_head is None:
            self.answer_head = list(self.tokenizer.encode(HY_START + "assistant" + HY_MIDDLE))
        h = self.answer_head
        m = len(h)
        for i in range(len(ids) - m, -1, -1):
            if list(ids[i:i + m]) == h:
                return i + m
        return 0


def load(opts, meta, worker=None):
    """Load Hy4-flash with the server options (server/options.py), on the model thread. Return
    (engine, defaults)."""
    from reclank.formats.gguf import GGUF, bpe_tokenizer_data
    from reclank.models.hy4.gpu import Hy4GPU
    from reclank.models.hy4.program import Hy4Cache, Hy4Prog
    np.seterr(over="ignore")
    if opts.backend == "cpu":
        raise SystemExit("Hy4-flash: the GPU only (models/hy4/model.py is the CPU reference)")
    if opts.mmproj:
        raise SystemExit("--mmproj: Hy4-flash's vision tower is not done")
    path = os.path.abspath(os.path.expanduser(opts.model))
    first = GGUF(path, stage=False)
    text = open(opts.template).read() if opts.template else first.meta.get("tokenizer.chat_template")
    if not text:
        raise SystemExit("%s: no chat template (tokenizer.chat_template; --template)" % path)
    tok = Hy4Tok(bpe_tokenizer_data(first), text, first.meta.get("tokenizer.ggml.eos_token_id", 0))
    ctx = opts.ctx or 32768
    print("loading %s ..." % path, flush=True)
    t0 = time.time()
    model = Hy4Prog(path)
    # --mtp N (N > 0): the MTP block (blk.42) drafts N tokens a round. Off by default: on the 4090 with
    # the Q4_K_M experts (59 hot of 512 a layer) a verify group of 2 took 80 ms against a step's 49 (the
    # cold experts of the CPU: each token's own), so 1 draft (81% accepted) only broke even (19.3 tok/s
    # against 20.4); the block's experts (BF16) and its programs then take no memory.
    mtp = max(0, opts.mtp or 0)
    dev = Hy4GPU(model, hot_gb=opts.hot_gb, ctx=ctx, mtp=mtp > 0)
    eng = Hy4Engine(model, dev, tok, ctx, Hy4Cache, contexts=getattr(opts, "contexts", 4),
                    contexts_gb=getattr(opts, "contexts_gb", 16.0))
    eng.worker = worker
    eng.think_budget = max(0, opts.think_budget)
    eng.wrap_left = max(0, opts.wrap_left)
    eng.crash_dir = opts.crash_dir
    eng.wrap_think = tok.encode(WRAP_THINK)
    eng.wrap_answer = tok.encode(WRAP_ANSWER)
    eng.think_force = tok.encode(THINK_CLOSE)
    eng.ends_line = newline_test(tok.decode)
    if mtp and not dev.has_mtp:
        print("--mtp: %s has no MTP block (blk.%d.nextn); plain steps" % (path, model.cfg.L), file=sys.stderr,
              flush=True)
    eng.mtp = mtp if dev.has_mtp else 0
    from reclank.core.speculative import mtp_stop
    eng.mtp_stop = mtp_stop(0.0)
    eng._load = (opts, 1, "off")
    _device_up(eng)
    from reclank.backends.cpu import cops as _cops
    _cops.team_warn()
    # the template's levels: no_think, high (its default), max
    thinking = opts.thinking or "high"
    think = {"auto": "high", "on": "high", "medium": "high", "low": "high", "xhigh": "max"}.get(thinking, thinking)
    # generation_config.json of the model: temperature 0.9, no top-k nor top-p
    defaults = {"temperature": 0.9, "top_k": None, "top_p": 1.0, "max_tokens": 8192, "model_id": "hy4-flash",
                "thinking": None if think in ("off", "no_think") else think}
    print("ready in %.0f s: context %d, %d hot experts in each layer; thinking %s; MTP %s; the end of a turn %s" % (
        time.time() - t0, ctx, dev.n_slots, defaults["thinking"] or "off",
        "%d drafts" % eng.mtp if eng.mtp else "off", HY_END), flush=True)
    return eng, defaults

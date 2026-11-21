"""The chat of Hy4-flash: the tokenizer with the template of the GGUF file (Hy4Tok), the think levels of
a request (effort_of), and the parser of the answer (hy4_parse_output: the reasoning and the tool
calls).

The template (the file's tokenizer.chat_template) writes each turn as
<｜hy_start:6124c78e｜>role<｜hy_middle:6124c78e｜> ... <｜hy_end:6124c78e｜>; a leading system turn carries the
tools and <｜reasoning_mode:6124c78e｜>reasoning_effort:<no_think|high|max>; the answer opens
<think:6124c78e> (and closes it at once for no_think). A tool call is
<tool_calls:..><tool_call:..>name<arg_key:..>k</arg_key:..><arg_value:..>v</arg_value:..>...</tool_call:..></tool_calls:..>.

Hy4Tok.decode gives the parsers of the other families their markers: the think tokens as the channel
of models/gemma4/chat.py, the tool tokens without their suffix. Its tokenizer view (t) names Hy4's
think, turn and tool tokens with the names models/qwen/engine.py and core/think_guard.py look up
(<think>, </think>, <|im_start|>, <tool_call>): the encoder itself knows only the file's names, so
"<think>" in a user's text stays text.
"""
from __future__ import annotations

import re

from reclank.models.qwen.chat import _call, _plain, _value, TOOLS, QwenTok

SUFFIX = ":6124c78e"
THINK_OPEN, THINK_END = "<think%s>" % SUFFIX, "</think%s>" % SUFFIX
HY_START, HY_MIDDLE, HY_END = ("<｜hy_%s%s｜>" % (w, SUFFIX) for w in ("start", "middle", "end"))
# the decode of the special tokens for the parsers (the others: their text)
DECODE = {THINK_OPEN: "<|channel>thought\n", THINK_END: "<channel|>", HY_END: ""}
for _w in ("tool_calls", "tool_call", "arg_key", "arg_value", "tool_response"):
    DECODE["<%s%s>" % (_w, SUFFIX)] = "<%s>" % _w if _w != "tool_calls" else ""
    DECODE["</%s%s>" % (_w, SUFFIX)] = "</%s>" % _w if _w != "tool_calls" else ""
# the names of the other families for Hy4's tokens (the view of the tokenizer: Hy4Tok.t)
ALIAS = {"<think>": THINK_OPEN, "</think>": THINK_END, "<|im_start|>": HY_START,
         "<tool_call>": "<tool_call%s>" % SUFFIX, "</tool_call>": "</tool_call%s>" % SUFFIX}
# the words that close a think part at --think-budget, and that wrap up near the end of the context
THINK_CLOSE = "\n\nI have thought about this long enough; now I write the answer.\n" + THINK_END
WRAP_THINK = "\n\nThe context is almost full, so I stop thinking and answer briefly now.\n" + THINK_END
WRAP_ANSWER = "\n\n(The context is almost full, so I wrap up briefly now.)\n\n"


class _View:
    """The tokenizer with the aliased names in special (the lookups of the engine and the guard)."""

    def __init__(self, t):
        self._t = t
        self.special = dict(t.special)
        for k, v in ALIAS.items():
            if v in t.special:
                self.special[k] = t.special[v]

    def __getattr__(self, name):
        return getattr(self._t, name)


class Hy4Tok(QwenTok):
    """QwenTok on the tokenizer of the GGUF (formats.gguf bpe_tokenizer_data) and its template."""

    def __init__(self, data, template_text, eos_id):
        super().__init__(data, None, template_text)
        self.real = self.t
        self.t = _View(self.real)
        self.stop_ids = sorted({int(eos_id), self.real.special[HY_END]})

    def encode(self, text):
        return self.real.encode(text)

    def decode(self, ids, skip_special_tokens=False):
        t = self.real
        parts, run = [], []

        def flush():
            if run:
                parts.append(t.decode(run))
                run.clear()
        for i in ids:
            tok = t.id_to_token.get(int(i), "")
            if tok in t.special:
                flush()
                parts.append(DECODE.get(tok, tok))
            else:
                run.append(i)
        flush()
        return "".join(parts)

    def apply_chat_template(self, messages, add_generation_prompt=True, thinking=None, tools=None,
                            empty_thought_block=True, effort=None, preserve=None):
        kw = {}
        if preserve is not None:
            kw["preserved_thinking"] = bool(preserve)
        return self.template.render(messages=messages, tools=tools or None,
                                    add_generation_prompt=add_generation_prompt,
                                    reasoning_effort=effort or "no_think", **kw)


# The levels of a request to the template's (None: no think part)
EFFORT = {"none": None, "off": None, "disabled": None, "false": None, "no_think": None,
          "minimal": "high", "low": "high", "medium": "high", "high": "high", "on": "high", "true": "high",
          "enabled": "high", "xhigh": "max", "max": "max"}


def effort_of(req, default):
    """The think level of a request: "high", "max", or None (no think part), else default."""
    kw = req.get("chat_template_kwargs") or {}
    level = default
    for v in (kw.get("reasoning_effort"), (req.get("reasoning") or {}).get("effort")
              if isinstance(req.get("reasoning"), dict) else None, req.get("reasoning_effort")):
        if v is not None:
            level = EFFORT.get(str(v).lower(), level)
    for v in (kw.get("enable_thinking"), req.get("thinking")):
        if isinstance(v, dict):
            v = v.get("type")
        if v is None:
            continue
        if EFFORT.get(str(v).lower(), "high") is None:
            level = None
        elif level is None:
            level = "high"
    return level


CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
ARG = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.S)
OPEN = "<tool_call>"


def hy4_parse_output(text):
    """The reasoning (the channel of models/gemma4/chat.py) and the tool calls of Hy4's form:
    <tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>...</tool_call> (a value of a string
    parameter as it is, else JSON). A call not yet complete is pending: a stream holds it."""
    from reclank.models.gemma4.chat import parse_output as gemma_parse_output
    p = gemma_parse_output(text)
    calls = []

    def call(m):
        inner = m.group(1)
        k = inner.find("<arg_key>")
        name = (inner if k < 0 else inner[:k]).strip()
        if not name:
            return m.group(0)
        props = TOOLS.get(name, {})
        args = {key.strip(): _value(val, props.get(key.strip())) for key, val in ARG.findall(inner)}
        calls.append(_call(name, args))
        return ""
    body = CALL.sub(call, p["content"])
    pending = ""
    i = body.find(OPEN)
    if i >= 0:
        body, pending = body[:i], body[i:]
    else:
        for k in range(min(len(body), len(OPEN) - 1), 0, -1):
            if OPEN.startswith(body[-k:]):
                body, pending = body[:-k], body[-k:]
                break
    return {"reasoning": _plain(p["reasoning"]), "content": _plain(body.strip()),
            "tool_calls": _plain(p["tool_calls"]) + calls, "pending": _plain(pending)}

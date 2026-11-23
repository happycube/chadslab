"""The chat of Inkling 2 Mini: the tokenizer with the model's chat_template.jinja (InklingTok), the think
level of a request (effort_of), and the parser of the answer (inkling_parse_output: the reasoning, the
text and the tool calls).

The template (chat_template.jinja of the checkpoint) writes each message as <|message_ROLE|>[name]
<|content_KIND|>body<|end_message|>: a system message "Thinking effort level: x" (none 0, minimal 0.1,
low 0.2, medium 0.7, high 0.9, xhigh and max 0.99; 0.9 when the request gives none) before the first
message that is not a system one, the tools as <|message_system|>tool_declare<|content_xml|>[json specs]
<|end_message|>. There is no head of the answer: the model writes <|message_model|> itself, then
<|content_thinking|>...<|end_message|> (the reasoning), <|message_model|><|content_text|>...<|end_message|>
(the answer), or <|message_model|>NAME<|content_invoke_tool_json|>{"name": .., "args": {..}}
<|end_message|> (a tool call), and ends with <|content_model_end_sampling|> (eos 200006).

InklingTok.decode keeps the special tokens as their names (the parser reads the messages). Its
tokenizer view (t) names the thinking and turn tokens with the names models/qwen/engine.py and
core/think_guard.py look up (<think>, </think>, <|im_start|>, <tool_call>).
"""
from __future__ import annotations

import json
import os
import re

from reclank.models.qwen.chat import _call, _generation_ext
from reclank.models.qwen.tokenizer import QwenTokenizer

MSG_MODEL, END, EOS = "<|message_model|>", "<|end_message|>", "<|content_model_end_sampling|>"
THINKING, TEXT, TOOL_JSON = "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>"
ALIAS = {"<think>": THINKING, "</think>": END, "<|im_start|>": MSG_MODEL, "<tool_call>": TOOL_JSON,
         "</tool_call>": END}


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


def _tojson(x, indent=None, separators=None, sort_keys=False, **_kw):
    """transformers' tojson: json.dumps with its arguments (the template's sort_keys and separators)."""
    return json.dumps(x, ensure_ascii=False, indent=indent, separators=separators, sort_keys=sort_keys)


class InklingTok:
    """The tokenizer interface of the server (QwenTok's) on tokenizer.json and chat_template.jinja."""

    def __init__(self, path):
        import jinja2
        path = os.path.expanduser(path)
        self.real = QwenTokenizer(os.path.join(path, "tokenizer.json"))
        self.t = _View(self.real)
        self.stop_ids = [self.real.special[EOS]]
        self.bos_token = ""
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True,
                                 extensions=["jinja2.ext.loopcontrols", _generation_ext()])
        env.filters["tojson"] = _tojson

        def raise_exception(msg):
            raise ValueError(msg)
        env.globals["raise_exception"] = raise_exception
        self.template = env.from_string(open(os.path.join(path, "chat_template.jinja"), encoding="utf-8").read())

    def encode(self, text):
        return self.real.encode(text)

    def decode(self, ids, skip_special_tokens=False):
        return self.real.decode([int(i) for i in ids])

    def apply_chat_template(self, messages, add_generation_prompt=True, thinking=None, tools=None,
                            empty_thought_block=True, effort=None, preserve=None):
        # OpenAI's "developer" role (newer clients) as "system": the template knows no other (deepseek41's rule)
        messages = [dict(m, role="system") if m.get("role") == "developer" else m for m in messages]
        return self.template.render(messages=messages, tools=tools or None,
                                    reasoning_effort=effort if effort is not None else "none")


# The levels of a request to the template's names (its effort_map); None: no thinking ("none", 0)
EFFORT = {"none": None, "off": None, "disabled": None, "false": None, "no_think": None,
          "minimal": "minimal", "low": "low", "medium": "medium", "high": "high", "on": "high",
          "true": "high", "enabled": "high", "auto": "high", "xhigh": "xhigh", "max": "max"}


def effort_of(req, default):
    """The think level of a request: a name of the template's effort_map, or None (effort 0), else default."""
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


MESSAGE = re.compile(r"<\|message_model\|>(.*?)(<\|content_[a-z_]+\|>)(.*?)(<\|end_message\|>|$)", re.S)


def inkling_parse_output(text):
    """The reasoning, the text and the tool calls of an answer (the messages of the module text). A tool
    call not yet complete is pending (a stream holds it); text before the first message is content."""
    text = text.replace(EOS, "")
    reasoning, content, calls, pending = [], [], [], ""
    first = text.find(MSG_MODEL)
    head = text if first < 0 else text[:first]
    if head.strip():
        content.append(head)
    for m in MESSAGE.finditer(text, max(first, 0)) if first >= 0 else ():
        name, kind, body, end = m.group(1), m.group(2), m.group(3), m.group(4)
        if kind == THINKING:
            reasoning.append(body)
        elif kind == TOOL_JSON:
            if not end:
                pending = m.group(0)
                continue
            try:
                obj = json.loads(body)
                calls.append(_call(obj.get("name") or name.strip(), obj.get("args") or {}))
            except (ValueError, AttributeError):
                content.append(body)
        else:
            content.append(body)
    if first >= 0 and not pending:
        # a message opened but not yet its kind (the stream's last tokens): hold it
        tail = text[text.rfind(MSG_MODEL):]
        if not re.search(r"<\|content_[a-z_]+\|>", tail):
            pending = tail
    return {"reasoning": "".join(reasoning), "content": "".join(content).strip(), "tool_calls": calls,
            "pending": pending}

"""The chat encoding of Qwen4 (Qwen4-35B-A3B): the messages and the tools of a
request as token ids, as the Python encoder of the model makes them.

Ported from encoding_qwen4.py of Qwen/Qwen4-35B-A3B (Qwen4ChatEncoder;
Apache License 2.0; Copyright 2026 Alibaba Cloud). See THIRD_PARTY_NOTICES.md.
The parts for training (the labels) are not ported.

The encoder makes a list of segments. A segment of the protocol (the turn
markers, <think>, <tool_call>, the media pads) is tokenized with its special
tokens. A segment of data (the text of a message, a tool schema, the body of
a tool call) is tokenized as plain text: a "<|im_end|>" in a file of a tool
result stays characters, and the model never sees the token there. Each
segment is tokenized alone, so no BPE piece crosses a segment boundary.
These are the ids of the model's training. The Jinja template of
tokenizer-compat/ gives the same text, but its text tokenized as one string
gives other ids at some boundaries (README-tokenizer.md of the model).

The think levels: reasoning_effort xhigh, high (the default), low or off. The
level is the line "Reasoning effort is set to <level>." in a system turn
first (off too). The prompt ends with "<|im_start|>assistant\\n<think>";
with off, also "</think>" (an empty think part).
"""
from __future__ import annotations

import copy
import json

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
TOOL_CALL_O, TOOL_CALL_C = "<tool_call>", "</tool_call>"
THINK_O, THINK_C = "<think>", "</think>"
VISION_START, VISION_END = "<|vision_start|>", "<|vision_end|>"
IMAGE_PAD, VIDEO_PAD = "<|image_pad|>", "<|video_pad|>"
AUDIO_START, AUDIO_END, AUDIO_PAD = "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>"

ROLES = ("system", "user", "assistant", "tool")
EFFORTS = ("xhigh", "high", "low", "off")
# (enable_thinking, reasoning_effort) -> the level; a pair not here conflicts
THINKING = {(None, None): "high", (None, "off"): "off", (None, "low"): "low", (None, "high"): "high",
            (None, "xhigh"): "xhigh", (False, None): "off", (False, "off"): "off",
            (True, None): "high", (True, "low"): "low", (True, "high"): "high", (True, "xhigh"): "xhigh"}

# The levels of a request (reasoning_effort, thinking, --thinking) to those of
# Qwen4 (None: off). medium and the switches "on" go to its default, high.
EFFORT4 = {"none": None, "off": None, "disabled": None, "false": None,
           "minimal": "low", "low": "low", "medium": "high", "auto": "high", "high": "high",
           "on": "high", "true": "high", "enabled": "high", "xhigh": "xhigh", "max": "xhigh"}

TOOLS_PROSE = ("# Tools\n\n"
               "You may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n"
               "<tools>\n")
TOOLS_PROSE2 = "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
TOOLS_EXAMPLE = ("<function={function-name}>\n"
                 "<parameter={parameter-name}>\n"
                 "{parameter-value}\n"
                 "</parameter>\n"
                 "</function>\n")


class Segment:
    """A piece of the prompt: its text, special (True: the protocol, its
    special tokens are tokens; False: data, plain text), and a tag (where it
    comes from: "user/content", "tc/body", "user/content/video", ...)."""
    __slots__ = ("text", "special", "tag")

    def __init__(self, text, special, tag=""):
        self.text, self.special, self.tag = text, special, tag

    def __repr__(self):
        return "Segment(%s %s %r)" % ("S" if self.special else ".", self.tag, self.text)


def level(enable_thinking=None, reasoning_effort=None):
    """The think level of the two switches of the model (Qwen4ChatEncoder.normalize_thinking_controls)."""
    if enable_thinking is not None and not isinstance(enable_thinking, bool):
        raise ValueError("enable_thinking %r: expected true, false or none" % (enable_thinking,))
    if reasoning_effort is not None and reasoning_effort not in EFFORTS:
        raise ValueError("reasoning_effort %r: expected one of %s" % (reasoning_effort, ", ".join(EFFORTS)))
    got = THINKING.get((enable_thinking, reasoning_effort))
    if got is None:
        raise ValueError("conflicting thinking settings: enable_thinking=%r, reasoning_effort=%r"
                         % (enable_thinking, reasoning_effort))
    return got


def as_text(v):
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def reasoning_text(r):
    """The text of reasoning_content: a string, or a list of parts (the text
    of the text parts; another part as its JSON)."""
    if r is None:
        return ""
    if isinstance(r, str):
        return r
    if isinstance(r, list):
        out = []
        for p in r:
            if isinstance(p, str):
                out.append(p)
            elif isinstance(p, dict) and p.get("type") in (None, "text"):
                out.append(p.get("text", ""))
            else:
                out.append(as_text(p))
        return "".join(out)
    return as_text(r)


def arguments(a, strict=True):
    """The arguments of a tool call as (key, value) pairs in their order: a
    JSON string (OpenAI), a dict (transformers), or a list of dicts."""
    if a is None:
        return []
    if isinstance(a, str):
        s = a.strip()
        if not s:
            return []
        try:
            a = json.loads(s)
        except ValueError:
            if strict:
                raise ValueError("tool arguments are not valid JSON: %r" % (a,))
            return [("", a)]
    if isinstance(a, dict):
        return list(a.items())
    if isinstance(a, list):
        pairs = []
        for item in a:
            if isinstance(item, dict):
                pairs.extend(item.items())
            elif strict:
                raise ValueError("an element of a list of arguments must be a dict: %r" % (item,))
        return pairs
    if strict:
        raise ValueError("arguments of type %s" % type(a).__name__)
    return [("", a)]


def tools_of(tools):
    """The tools of a request in the form {"type": "function", "function": {...}}."""
    out = []
    for t in tools or []:
        if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
            out.append(t)
        elif isinstance(t, dict) and "function" in t:
            out.append({"type": "function", "function": t["function"]})
        elif isinstance(t, dict):
            out.append({"type": "function", "function": t})       # a bare function schema
        else:
            raise ValueError("a tool: %r" % (t,))
    return out


def _call_index(calls):
    """The id of each tool call to (its place from 1, its function's name);
    a call with no id is skipped, a repeated id keeps the first."""
    index = {}
    if not isinstance(calls, list):
        return index
    for pos, c in enumerate(calls, start=1):
        if not isinstance(c, dict) or c.get("id") is None:
            continue
        key = str(c["id"])
        if key not in index:
            f = c.get("function")
            index[key] = (pos, f.get("name") if isinstance(f, dict) else c.get("name"))
    return index


def reorder_tool_results(msgs):
    """Each run of tool messages in the order of the calls of the assistant
    turn before it (tool_call_id = tool_calls[].id). A run where an id is
    missing or unknown stays as it is."""
    out, index, i, n = [], {}, 0, len(msgs)
    while i < n:
        m = msgs[i]
        if m.get("role") == "assistant":
            index = _call_index(m.get("tool_calls"))
        if m.get("role") != "tool":
            out.append(m)
            i += 1
            continue
        run, unresolved = [], False
        while i < n and msgs[i].get("role") == "tool":
            tm = msgs[i]
            cid = tm.get("tool_call_id", tm.get("id"))
            got = index.get(str(cid)) if cid is not None else None
            unresolved |= got is None
            run.append((got[0] if got else 0, len(run), tm, got[1] if got else None))
            i += 1
        if unresolved:
            out.extend(t[2] for t in run)
            continue
        run.sort(key=lambda t: (t[0], t[1]))
        for _pos, _off, tm, name in run:
            r = dict(tm)
            if name is not None:
                r["tool"] = name
                if "name" in r:
                    r["name"] = name
            out.append(r)
    return out


def normalize(messages, preserve_thinking=True):
    """A copy of the messages: developer as system, reasoning as
    reasoning_content, the tool results in the order of the calls. Without
    preserve_thinking, the reasoning of the assistant turns before the last
    user turn is dropped."""
    if preserve_thinking is None:
        preserve_thinking = True
    if not isinstance(preserve_thinking, bool):
        raise ValueError("preserve_thinking %r: expected true, false or none" % (preserve_thinking,))
    msgs = copy.deepcopy(messages)
    for m in msgs:
        if m.get("role") == "developer":
            m["role"] = "system"
        if m.get("role") not in ROLES:
            raise ValueError("message role %r: expected one of %s" % (m.get("role"), ", ".join(ROLES)))
        if "reasoning_content" not in m and "reasoning" in m:
            m["reasoning_content"] = m.pop("reasoning")
    if not preserve_thinking:
        last_user = next((i for i in range(len(msgs) - 1, -1, -1) if msgs[i].get("role") == "user"), -1)
        for i, m in enumerate(msgs):
            if i < last_user and m.get("role") == "assistant":
                m["reasoning_content"] = []
    return reorder_tool_results(msgs)


class Qwen4Encoder:
    """The segments of a chat and their ids (tok: a QwenTokenizer of the
    model's tokenizer-compat/tokenizer.json: encode for the protocol,
    encode_plain for the data)."""

    def __init__(self, tok, strict_arguments=True):
        self.tok = tok
        self.strict = strict_arguments

    # ---- the segments

    def encode(self, messages, tools=None, add_generation_prompt=True, enable_thinking=None,
               reasoning_effort=None, preserve_thinking=True):
        effort = level(enable_thinking, reasoning_effort)
        msgs = normalize(messages, preserve_thinking)
        segs = []
        tl = tools_of(tools)
        msgs.insert(0, {"role": "system", "content": "Reasoning effort is set to %s." % effort})
        if tl and not (msgs and msgs[0].get("role") == "system"):
            msgs.insert(0, {"role": "system", "content": ""})
        for i, m in enumerate(msgs):
            role = m["role"]
            if role == "system":
                self._system(segs, m, tl if i == 0 else None)
            elif role == "user":
                self._sp(segs, IM_START + "user\n", "user/role")
                self._content(segs, m.get("content"), "user/content")
                self._sp(segs, IM_END + "\n", "user/role")
            elif role == "assistant":
                self._assistant(segs, m)
            else:
                # the call ids and the old <tool_response> wrappers are not written
                self._sp(segs, IM_START + "tool\n", "tool/role")
                self._content(segs, m.get("content"), "tool/content")
                self._sp(segs, "\n" + IM_END + "\n", "tool/role")
        if add_generation_prompt:
            # no newline after <think>: the next token is </think> (no
            # reasoning) or the reasoning
            self._sp(segs, IM_START + "assistant\n", "gen")
            self._sp(segs, THINK_O, "gen")
            if effort == "off":
                self._sp(segs, THINK_C, "gen")
        return segs

    @staticmethod
    def _sp(segs, text, tag):
        if text:
            segs.append(Segment(text, True, tag))

    @staticmethod
    def _dt(segs, text, tag):
        if text:
            segs.append(Segment(text, False, tag))

    def _system(self, segs, m, tl):
        self._sp(segs, IM_START + "system\n", "sys/role")
        content = []
        self._content(content, m.get("content"), "sys/content")
        segs.extend(content)
        if tl:
            if any(s.text for s in content):
                self._sp(segs, "\n\n", "sys/sep")
            self._sp(segs, TOOLS_PROSE, "tools/prose")
            for t in tl:
                self._dt(segs, json.dumps(t, ensure_ascii=False), "tools/schema")
                self._sp(segs, "\n", "tools/sep")
            self._sp(segs, TOOLS_PROSE2, "tools/prose2")
            self._sp(segs, TOOL_CALL_O + "\n", "tools/ex")
            self._dt(segs, TOOLS_EXAMPLE, "tools/ex")
            self._sp(segs, TOOL_CALL_C, "tools/ex")
        self._sp(segs, IM_END + "\n", "sys/role")

    def _assistant(self, segs, m):
        self._sp(segs, IM_START + "assistant\n", "asst/role")
        block = []
        self._content(block, m.get("content"), "asst/content")
        # the outer whitespace of the content's text, up to the first media
        # segment: an answer re-encoded in the next turn gives the same ids
        for seq, strip in ((block, str.lstrip), (reversed(block), str.rstrip)):
            for s in seq:
                if not s.text:
                    continue
                if s.special:
                    break
                s.text = strip(s.text)
                if s.text:
                    break
        # every assistant turn of the history has one think part, empty or not
        self._sp(segs, THINK_O, "asst/think")
        self._dt(segs, reasoning_text(m.get("reasoning_content")).strip(), "asst/think")
        self._sp(segs, THINK_C, "asst/think")
        segs.extend(s for s in block if s.text)
        for c in m.get("tool_calls") or []:
            self._call(segs, c)
        self._sp(segs, IM_END, "asst/role")
        self._sp(segs, "\n", "asst/role")

    def _call(self, segs, c):
        f = c["function"] if isinstance(c.get("function"), dict) else c
        name = f.get("name", "")
        # the body is one data segment: tokenized as one text, as the model
        # writes it (<function=bash> is "=b" "ash", not "=" "bash")
        body = ["<function=", name, ">\n"]
        for k, v in arguments(f.get("arguments"), self.strict):
            body += ["<parameter=", as_text(k), ">\n", as_text(v), "\n</parameter>\n"]
        body.append("</function>\n")
        self._sp(segs, TOOL_CALL_O + "\n", "tc/open")
        self._dt(segs, "".join(body), "tc/body")
        self._sp(segs, TOOL_CALL_C, "tc/close")

    def _content(self, segs, content, tag):
        if content is None:
            return
        if isinstance(content, str):
            self._dt(segs, content, tag)
            return
        if not isinstance(content, list):
            self._dt(segs, as_text(content), tag)
            return
        for p in content:
            if isinstance(p, str):
                self._dt(segs, p, tag)
                continue
            kind = p.get("type")
            if kind == "text":
                self._dt(segs, p.get("text", "") or "", tag)
            elif kind in ("image", "image_url"):
                self._sp(segs, VISION_START + IMAGE_PAD + VISION_END, tag + "/image")
            elif kind in ("video", "video_url"):
                self._sp(segs, VISION_START + VIDEO_PAD + VISION_END, tag + "/video")
            elif kind in ("audio", "audio_url", "input_audio"):
                self._sp(segs, AUDIO_START + AUDIO_PAD + AUDIO_END, tag + "/audio")
            else:
                raise ValueError("content part type %r: expected text, image, image_url, video, video_url "
                                 "or audio" % (kind,))

    # ---- the ids

    def ids(self, segs):
        out = []
        for s in segs:
            out += self.tok.encode(s.text) if s.special else self.tok.encode_plain(s.text)
        return out

    @staticmethod
    def text(segs):
        return "".join(s.text for s in segs)

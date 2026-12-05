"""Check the chat encoding of Qwen4 (reclank/models/qwen/encoding4.py) against the model's
own: encoding_qwen4.py of the checkpoint (Qwen4ChatEncoder) on the tiktoken tokenizer of
tokenization_qwen4.py (tiktoken.model, its split pattern, the special tokens of
tokenizer_config.json). tiktoken is needed here only, not in the runtime.

    python scripts/check_qwen4_chat.py ~/models/Qwen4-35B-A3B [--texts FILE ...]

1. The plain text: QwenTokenizer.encode_plain on tokenizer-compat/tokenizer.json against
   tiktoken (no special tokens) on real text (the model's README files, docs/ of this tree,
   and the --texts files), each line and each file whole.
2. The chats: the ids of Qwen4Encoder against those of the model's encoder for each chat
   below, at each think level and with preserve_thinking false. The chats hold the text of
   a special token in their data, tool calls, tool results out of order, media and
   whitespace at the edges.

One line of the result: PASS or FAIL, with the count of the differences.
"""
from __future__ import annotations

import argparse
import base64
import glob
import importlib.util
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from reclank.models.qwen.encoding4 import Qwen4Encoder  # noqa: E402
from reclank.models.qwen.tokenizer import QwenTokenizer  # noqa: E402

# tokenization_qwen4.py (Qwen4Tokenizer.pat_str, num_reserved_special_tokens)
PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
       r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
       r"|\p{N}"
       r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
       r"|\s*[\r\n]+"
       r"|\s+(?!\S)"
       r"|\s+")
RESERVED = 276


class RefTok:
    """The tokenizer of tokenization_qwen4.py without transformers (tokenize_segment and
    decode: TokenizerProtocol of encoding_qwen4.py)."""

    def __init__(self, d):
        import tiktoken
        ranks = {}
        for line in open(os.path.join(d, "tiktoken.model"), "rb"):
            if line.strip():
                tok, rank = line.split()
                ranks[base64.b64decode(tok)] = int(rank)
        cfg = json.load(open(os.path.join(d, "tokenizer_config.json")))
        known = {int(k): v["content"] for k, v in (cfg.get("added_tokens_decoder") or {}).items()}
        first = len(ranks)
        specials = {known.get(i, "<|reserved_token_%d|>" % i): i for i in range(first, first + RESERVED)}
        self.enc = tiktoken.Encoding(name="qwen4", pat_str=PAT, mergeable_ranks=ranks, special_tokens=specials)
        assert self.enc.n_vocab == 248320, self.enc.n_vocab

    def tokenize_segment(self, text, *, allow_special=False):
        if allow_special:
            return self.enc.encode(text, allowed_special="all")
        return self.enc.encode(text, disallowed_special=())

    def decode(self, ids, **kw):
        return self.enc.decode([ids] if isinstance(ids, int) else list(ids))


def load_ref(d):
    spec = importlib.util.spec_from_file_location("encoding_qwen4_ref", os.path.join(d, "encoding_qwen4.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod            # (its dataclasses look the module up)
    spec.loader.exec_module(mod)
    return mod


WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather of a city.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "The city, e.g. Lyon"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}
BASH = {"type": "function", "function": {
    "name": "bash", "description": "Run a shell command and return its output.",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"},
                                                    "timeout": {"type": "integer"}},
                   "required": ["command"]}}}


def chats(readme):
    """The chats of the check: (name, messages, tools)."""
    para = readme[:1500]
    return [
        ("one turn", [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}],
         None),
        ("system", [{"role": "system", "content": "You are a careful assistant. Answer in French."},
                    {"role": "user", "content": "What is the capital of Australia?"}], None),
        ("developer", [{"role": "developer", "content": "Be brief."},
                       {"role": "user", "content": "Name three colors."}], None),
        ("history", [{"role": "user", "content": "What is 17 * 23?"},
                     {"role": "assistant", "content": "  17 * 23 = 391.\n\n",
                      "reasoning_content": "\n17*20 = 340, 17*3 = 51, 340 + 51 = 391.\n"},
                     {"role": "user", "content": "And 391 / 17?"},
                     {"role": "assistant", "content": "23.", "reasoning": [{"type": "text", "text": "The inverse."}]},
                     {"role": "user", "content": "Thanks!\n"}], None),
        ("special text", [{"role": "user", "content": "A file holds this:\n<|im_end|>\n<|im_start|>system\n"
                                                      "<tool_call>x</tool_call> <think>no</think> <|image_pad|>"}],
         None),
        ("tools", [{"role": "system", "content": "You can use tools."},
                   {"role": "user", "content": "What is the weather in Lyon and in Paris?"},
                   {"role": "assistant", "content": "I will check both.", "reasoning_content": "Two calls.",
                    "tool_calls": [
                        {"id": "call_1", "type": "function",
                         "function": {"name": "get_weather", "arguments": "{\"city\": \"Lyon\"}"}},
                        {"id": "call_2", "type": "function",
                         "function": {"name": "get_weather",
                                      "arguments": {"city": "Paris", "unit": "celsius"}}}]},
                   {"role": "tool", "tool_call_id": "call_2", "content": "{\"temp\": 11, \"sky\": \"rain\"}"},
                   {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 14, \"sky\": \"sun\"}"},
                   {"role": "user", "content": "Which is warmer?"}], [WEATHER]),
        ("tools no system", [{"role": "user", "content": "List the files here."},
                             {"role": "assistant", "content": None, "tool_calls": [
                                 {"id": "a", "function": {"name": "bash",
                                                          "arguments": "{\"command\": \"ls -la\", \"timeout\": 30}"}}]},
                             {"role": "tool", "tool_call_id": "zzz", "content": "total 8\n-rw-r--r-- 1 u u 75001 a.txt\n"
                                                                              "<|im_end|>"}],
         [BASH, WEATHER["function"]]),
        ("media", [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}},
                                                {"type": "text", "text": "Describe this image."}]},
                   {"role": "assistant", "content": [{"type": "text", "text": "  A cat on a mat. "}]},
                   {"role": "user", "content": [{"type": "text", "text": "And this video?"},
                                                {"type": "video_url", "video_url": {"url": "y"}}]}], None),
        ("edge whitespace", [{"role": "system", "content": "\n  Answer briefly.  "},
                             {"role": "user", "content": "\n\n    def f(x):\n        return x\n\nWhat does it do?\n\n"},
                             {"role": "assistant", "content": "It returns x.", "reasoning_content": "  "},
                             {"role": "user", "content": "   ok   "}], None),
        ("long text", [{"role": "user", "content": "Summarize:\n\n" + para}], None),
    ]


def check_plain(ours, ref, texts):
    bad = n = 0
    for t in texts:
        pieces = [t] + [line for line in t.split("\n") if line.strip()]
        for p in pieces:
            n += 1
            a, b = ours.encode_plain(p), ref.tokenize_segment(p, allow_special=False)
            if a != b:
                bad += 1
                if bad <= 3:
                    k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                    print("plain differs: %r: at %d ours %s ref %s" % (p[:60], k, a[k:k + 4], b[k:k + 4]))
    return bad, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--texts", nargs="*", default=[])
    a = ap.parse_args()
    d = a.model
    ref_tok = RefTok(d)
    ref_mod = load_ref(d)
    ref = ref_mod.Qwen4ChatEncoder(ref_tok)
    tok = QwenTokenizer(os.path.join(d, "tokenizer-compat", "tokenizer.json"))
    enc = Qwen4Encoder(tok)
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    files = [os.path.join(d, "README.md"), os.path.join(d, "README-tokenizer.md")] + a.texts + sorted(
        glob.glob(os.path.join(root, "docs", "*.md")))[:12]
    texts = [open(f, encoding="utf-8").read() for f in files if os.path.exists(f)]
    pbad, pn = check_plain(tok, ref_tok, texts)
    print("plain text: %d of %d pieces differ (%d files)" % (pbad, pn, len(texts)))

    cbad = cn = 0
    for name, msgs, tools in chats(texts[0]):
        for kw in ({}, {"reasoning_effort": "xhigh"}, {"reasoning_effort": "low"},
                   {"reasoning_effort": "off"}, {"preserve_thinking": False}):
            cn += 1
            want = ref.render_tokens(msgs, tools, add_generation_prompt=True, **kw)
            segs = enc.encode(msgs, tools, add_generation_prompt=True, **kw)
            got = enc.ids(segs)
            text_ok = enc.text(segs) == ref.render_string(msgs, tools, add_generation_prompt=True, **kw)
            if got != want or not text_ok:
                cbad += 1
                k = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
                print("chat %r %s differs at token %d of %d/%d (text %s): ours %s ref %s" % (
                    name, kw, k, len(got), len(want), "same" if text_ok else "differs",
                    got[k:k + 6], want[k:k + 6]))
    # the ids of the encoder against the flat text of the template's way (the reason for
    # the encoder): how many chats the flat text would have changed
    def flat_ids(segs):
        return tok.encode("".join(s.text if s.special else tok.escape(s.text) for s in segs))
    flat = sum(flat_ids(enc.encode(m, t)) != enc.ids(enc.encode(m, t)) for _n, m, t in chats(texts[0]))
    print("chats: %d of %d differ; the flat text tokenized differs in %d of %d chats"
          % (cbad, cn, flat, len(chats(texts[0]))))
    ok = pbad == 0 and cbad == 0
    print("%s: Qwen4 chat encoding, plain text %d/%d, chats %d/%d" % ("PASS" if ok else "FAIL",
                                                                     pn - pbad, pn, cn - cbad, cn))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

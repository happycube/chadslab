"""The Qwen models in the server (reclank/models/base.py): the Qwen3.5 family (Qwen3.6 35B A3B)
(qwen35moe: QwenGGUFProgram, QwenGPU) and Qwen3.8-Flash-Next (qwen4exp:
Qwen4CPU, Qwen4GPU), with one cache of --ctx tokens on the device and the
contexts of a few conversations (core/session.py, RowCache: their rows in
host memory, brought back to the device by the request that goes on from
one), MTP drafts (Qwen3.8 on the GPU), and the image encoder.

The cache: a prompt reads the tokens after the longest start that the cache
as it is or a point of a context holds; at the end of each prompt, and after
the last <|im_start|>assistant\n of each prompt, the recurrent state goes to
a point. The
template of the next turn writes the earlier answer in another form than
the model wrote it (Qwen3.6 drops its think part; Qwen3.8 keeps only the
reasoning_content that the client sends back), so the next prompt differs
from the cache there.

On a slow card (fewer than SLOW_CARD_SMS SMs: the Quadro P1000) the GPU
runs the prompts of QwenGPU and the CPU the decode (QwenEngine.cpu_decode).
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import traceback

import numpy as np

from reclank.core.messages import MEDIA_TYPES, PromptIds
from reclank.core.speculative import DeviceOp, relay
from reclank.core.session import RowCache, BufferRows, HostRows
from reclank.core.think_guard import ThinkGuard, newline_test, report, think_budget, think_left_open
from reclank.encoders import media as MD
from reclank.models.base import Engine
from reclank.models.qwen.chat import (THINK_CLOSE, TOOLS, WRAP_ANSWER, WRAP_THINK, QwenTok, _escaped,
                                      _message, _plain, lfm_parse_output, qwen_parse_output,
                                      thinking_of)
from reclank.models.qwen.encoding4 import EFFORT4

FAMILY = "qwen"
THOUGHT_OPEN = "<|channel>thought\n"     # the opener of the parser (models/gemma4/chat.py)
# The CUDA errors that leave the context unusable: after one the process
# exits (server/worker.py, EXIT_FATAL), so a supervisor
# (scripts/serve_forever.sh) can start it again. Out of memory is not one.
FATAL = re.compile(r"illegal (memory access|instruction|address)|unspecified launch failure|"
                   r"misaligned address|device-side assert|invalid program counter|"
                   r"hardware stack error|uncorrectable ECC|context is destroyed|"
                   r"cudaErrorLaunchFailure|CUDA_ERROR_LAUNCH_FAILED", re.I)
ARCHS = ("qwen35moe", "qwen4exp", "lfm2moe", "qwen35")
# the prompt of a lane (--lanes 2) in parts of this many tokens, with a pause after each (the other
# lane decodes between them: server/worker.py)
LANE_PART = int(os.environ.get("RECLANK_LANE_PART", "4096"))
# A card of fewer SMs than this (the Quadro P1000: 5) runs the prompts and the CPU the decode
# (QwenEngine.cpu_decode; RECLANK_QWEN_CPU_DECODE=0 or 1 sets it): Qwen3.6 35B on the P1000 alone
# decoded 12.5 tok/s, its dense K-quant products 38 ms of a step of 80 (k_kq_multi_i8 at about 25
# GB/s of the card's 80); the Xeon W-2133 alone 14.8, and the prompts on the P1000 2-4x the CPU's
SLOW_CARD_SMS = 8


def detect(meta):
    # (a checkpoint directory: the original Qwen3.8-Flash-Next, or an EXL3
    # directory of a dense model of the Qwen3.5 architecture, qwen3_5)
    return meta.get("general.architecture") in ARCHS or meta.get("model_type") in ("qwen4_exp", "qwen4_moe", "qwen3_5",
                                                                                     "qwen3_5_moe")


def qwen4_chat(meta):
    """True for Qwen4 (its checkpoint, model_type qwen4_moe, or a GGUF file of
    it, reclank.chat qwen4): its chat through its Python encoder (encoding4.py).
    RECLANK_QWEN_CHAT=jinja keeps the template of tokenizer-compat/;
    RECLANK_QWEN_CHAT=qwen4 takes the encoder for another file."""
    from reclank import settings
    force = settings.get("QWEN_CHAT", "")
    if force:
        return force == "qwen4"
    return (meta.get("model_type") == "qwen4_moe" or meta.get("reclank.chat") == "qwen4" or
            meta.get("tokenizer.ggml.pre") == "qwen4" or
            (meta.get("general.architecture") == "qwen4exp" and
             meta.get("qwen4exp.embedding_length_per_layer_input") == 128))


class QwenEngine(Engine):
    """Qwen4GPU (or Qwen4CPU), or QwenGPU (or QwenGGUFProgram), and one cache
    of ctx tokens."""

    family = FAMILY

    def __init__(self, model, dev, tok, ctx, cache_cls, contexts=4, contexts_gb=16.0):
        self.model = model
        self.dev = dev
        self.tokenizer = tok
        self.ctx = ctx
        self.cache_cls = cache_cls
        self.worker = None      # the model thread (server/worker.py): the encoders run there
        self.cache = None
        self.ids = []           # the keys of the tokens in the cache (media.keys)
        # The contexts: points of the recurrent state (state, n-gram ids,
        # logits or None, stream) and the rows of their positions. The state
        # of the DeltaNet cannot go back, so a prompt can reuse the cache only
        # from the end of the cache or from a point (core/session.py).
        self.ctxs = RowCache(self, contexts, contexts_gb * 1e9, "qwen4")
        # The head of the answer of a chat prompt (<|im_start|>assistant\n):
        # each prompt has a point after its last one.
        self.answer_head = None
        self.last_cached = 0    # the prompt tokens of the last request that the cache held
        self.last_text = ""
        self.mtp = 0            # --mtp: the drafts of a round (0: no MTP)
        self.mtp_adapt = None   # RECLANK_MTP_ADAPT: the count of each round from 1 .. mtp (AdaptiveDrafts)
        self.mtp_stop = 0.0     # the drafts of a round end at this product of their probabilities (0: mtp of them)
        self.h_end = None       # the stream of the model at the last position of the cache
        self.mtp_stats = [0, 0]  # drafts, accepted
        self.dflash = None      # --drafter: a DFlash 2 or DSpark drafter (DFlash2GPU, DSparkGPU) in place of the MTP layer
        # the think part: the budget, and the words that close it and wrap up
        self.think_budget = 0
        self.wrap_left = 0
        self.think_force = ()
        self.wrap_think = ()
        self.wrap_answer = ()
        self.ends_line = None     # (the think budget's wait for the end of a line: load)
        self.crash_dir = None
        # media input (--mmproj): the embedder, the default budgets, and a
        # cache of soft rows by media key
        self.embedder = None
        self.image_budget = 1024
        self.video_budget = 128
        self.video_frames = 32
        self._media_rows = {}
        # the decode on the CPU, the prompts on the GPU (a slow card: load). _host_n: the rows of
        # the cache from 0 that the host arrays hold as the device does (the device's copy is the
        # true one between the requests: the contexts read it)
        self.cpu_decode = False
        self._host_n = 0
        self.last_media = []
        # the lanes (--lanes 2, server/worker.py): coop hands the runs of a generation to the
        # scheduler (DeviceOp); lane is the models.qwen.lanes.Lane of this engine (None: lane A,
        # the model's own state); lanes are the engines of all the lanes (this one alone: [self])
        self.coop = False
        self.lane = None
        self.lanes = [self]
        self.index = 0

    # ---- the prompt

    def think_level(self, req, default):
        if self.tokenizer.encoder is not None:
            return thinking_of(req, default, EFFORT4, "high")
        return thinking_of(req, default)

    def think_off(self):
        return None

    def turn_fields(self, rec):
        return {"prompt_text": self.tokenizer.t.unescape(self.last_text),
                "raw": self.clean_raw(rec.get("raw", "")), "cached_tokens": self.last_cached}

    def prompt_ids(self, messages, level, tools=None, preserve=None, source=None):
        thinking, effort = level is not None, level
        TOOLS.clear()
        for tl in tools or []:
            f = tl.get("function", tl)
            TOOLS[f.get("name")] = (f.get("parameters") or {}).get("properties") or {}
        think = bool(thinking)
        msgs = [_message(m) for m in messages]
        if self.tokenizer.encoder is not None:
            return self._prompt_ids4(msgs, effort, tools, preserve, source)
        parts = [p for m in msgs if isinstance(m.get("content"), list) for p in m["content"]
                 if isinstance(p, dict) and p.get("type") in MEDIA_TYPES]
        for m in msgs:
            if isinstance(m.get("content"), list):
                # the template knows a video part by a key "video"
                m["content"] = [dict(p, video=True) if isinstance(p, dict)
                                and p.get("type") in ("video", "video_url") else p
                                for p in m["content"]]
        # The special tokens of the chat in the text of the messages and the
        # tools stay text (QwenTokenizer.escape): a file that holds
        # "<|im_end|>" must not end a turn of the prompt.
        esc = self.tokenizer.t.escape
        msgs = _escaped(msgs, esc)
        text = self.tokenizer.apply_chat_template(msgs, thinking=think, tools=_escaped(tools, esc),
                                                  effort=effort, preserve=preserve)
        if not parts:
            self.last_text = text
            return self.tokenizer.encode(text)
        items, videos = self._media_items(parts, source)
        if videos:
            # each <|video_pad|> of the template becomes the times and one pad
            # for each pair of frames (Qwen3VLProcessor.replace_video_token)
            pieces = text.split("<|video_pad|>")
            if len(pieces) != len(videos) + 1:
                raise ValueError("the prompt has %d video placeholders for %d videos"
                                 % (len(pieces) - 1, len(videos)))
            text = pieces[0] + "".join(v + p for v, p in zip(videos, pieces[1:]))
        self.last_text = text
        out_ids, spans = MD.expand_qwen(self.tokenizer.encode(text), items)
        out = PromptIds(out_ids)
        out.spans = spans
        self.last_media = [(sp.kind, sp.rows.shape[0], sp.key) for sp in spans]
        return out

    def _prompt_ids4(self, msgs, effort, tools, preserve, source):
        """The prompt of Qwen4 from its Python encoder (encoding4.py): the data of
        the messages and the tools tokenized as plain text, so no escape."""
        enc = self.tokenizer.encoder
        segs = enc.encode(msgs, tools, add_generation_prompt=True, reasoning_effort=effort or "off",
                          preserve_thinking=preserve)
        parts = [p for m in msgs if isinstance(m.get("content"), list) for p in m["content"]
                 if isinstance(p, dict) and p.get("type") in MEDIA_TYPES]
        if not parts:
            self.last_text = enc.text(segs)
            return enc.ids(segs)
        items, videos = self._media_items(parts, source)
        vs = [s for s in segs if s.tag.endswith("/video")]
        if len(vs) != len(videos):
            raise ValueError("the prompt has %d video placeholders for %d videos" % (len(vs), len(videos)))
        for s, v in zip(vs, videos):
            # the pad of a video becomes the times and one pad for each pair of frames
            s.text = s.text.replace("<|video_pad|>", v)
        self.last_text = enc.text(segs)
        out_ids, spans = MD.expand_qwen(enc.ids(segs), items)
        out = PromptIds(out_ids)
        out.spans = spans
        self.last_media = [(sp.kind, sp.rows.shape[0], sp.key) for sp in spans]
        return out

    def _media_items(self, parts, source):
        """The rows of the media parts: the items of expand_qwen (one for an
        image, one for each pair of frames of a video), and the text of each
        video. The encoder runs on the thread of the model."""
        from reclank.models.qwen.vision import video_text
        if self.embedder is None:
            raise ValueError("this server takes no image or video input (start it with --mmproj)")
        items, videos = [], []
        for part in parts:
            kind = part.get("type")
            t0 = time.time()
            if kind in ("video", "video_url"):
                data = source.video(part)
                key = MD.media_key(data) + ":v%d:%d" % (self.video_budget, self.video_frames)
                got = self._media_rows.get(key)
                if got is None:
                    got = self._on_model_thread(
                        lambda: self.embedder.video(data, self.video_budget, self.video_frames))
                    print("[qwen4] video %d pairs of frames of %dx%d tokens in %.2f s"
                          % (len(got), got[0][2][0], got[0][2][1], time.time() - t0),
                          file=sys.stderr, flush=True)
                videos.append(video_text(got))
                items += [MD.Media("video", r, "%s:%d" % (key, j), grid=g)
                          for j, (_t, r, g) in enumerate(got)]
            elif kind in ("image", "image_url"):
                data, budget = source.image(part, self.image_budget)
                key = MD.media_key(data) + ":%d" % budget
                got = self._media_rows.get(key)
                if got is None:
                    got = self._on_model_thread(lambda: self.embedder.image(data, budget))
                    print("[qwen4] image %dx%d tokens in %.2f s" % (got[1][0], got[1][1],
                                                                  time.time() - t0),
                          file=sys.stderr, flush=True)
                items.append(MD.Media("image", got[0], key, grid=got[1]))
            else:
                raise ValueError("this model takes images and video, not %r" % kind)
            self._media_rows[key] = got
            while len(self._media_rows) > 64:
                self._media_rows.pop(next(iter(self._media_rows)))
        return items, videos

    def _on_model_thread(self, fn):
        """Run fn (an encoder) on the thread of the model (its OpenMP team,
        the GPU) and return its value. An encoder on the GPU first frees the
        buffer of the copies of the mixed groups (QwenGPU.free_ring), which
        holds all the free memory but 0.8 GB."""
        def job():
            if self.dev is not None and getattr(self.embedder, "gpu", False):
                if getattr(self.embedder, "lent", False):
                    self.dev.release_warm()     # the encoder takes its room back
                else:
                    self.dev.free_ring()
            return fn()
        return self.worker.call(job) if self.worker is not None else job()

    def completion_ids(self, prompt):
        return self.tokenizer.encode(prompt)

    def open_channel(self, prompt_ids):
        """The opener of the think part for the parser of the answer of this
        request (reclank/server.py keeps it with the request): "<|channel>
        thought\n" when its prompt leaves <think> open. It was a field of the
        tokenizer, set by each prompt: a client's title request (max_tokens
        64: no think part) made just after its main request set it off, and
        the main answer (its reasoning, 20669 chars) came as content."""
        return THOUGHT_OPEN if think_left_open(prompt_ids, self.tokenizer.t.special) else ""

    def parse_output(self, text):
        if getattr(self.model.cfg, "family", "qwen") == "lfm2":
            return lfm_parse_output(text)
        return qwen_parse_output(text)

    def tool_done(self, text):
        return False

    def clean_raw(self, raw):
        return _plain(raw)

    def note_error(self, exc):
        """An error of a job: a fatal one (FATAL: the CUDA context is lost)
        makes the model thread end the process after the job."""
        if FATAL.search(str(exc)):
            self.fatal = exc

    def crash_report(self, exc, where_dir=None):
        """A fatal error: write a report to a new directory under
        --crash-dir (report.json: the error, its traceback, the record of
        the GPU program queued last (reclank.backends.cuda.runtime.where), the request, the
        cache, the memory of the GPU as GpuMem knows it; prompt.npy: the
        tokens, for scripts/replay_crash.py). No CUDA call: the context is
        lost. Return the directory."""
        base = where_dir or self.crash_dir
        if not base:
            return None
        d = os.path.join(base, time.strftime("crash-%Y%m%d-%H%M%S"))
        os.makedirs(d, exist_ok=True)
        rep = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "error": str(exc),
               "traceback": "".join(traceback.format_exception(exc)),
               "context": self.ctx, "request": getattr(self, "last_request", None)}
        try:
            from reclank.backends.cuda import runtime as G
            rep["where"] = G.where()
        except Exception as e:
            rep["where"] = "unknown: %s" % e
        try:
            dev = self.dev
            cd = getattr(dev, "cache_dev", None)
            rep["device"] = {
                "last_run": getattr(dev, "last_run", None),
                "share_to": getattr(cd, "share_to", None),
                "mix_cap": getattr(dev, "mix_cap", None),
                "programs": [str(k) for k in getattr(dev, "_lru", ())],
            }
            from reclank.backends.cuda.gpumm import mem
            m = mem()
            kinds = {}
            for b in list(m.blocks.values()):
                k = kinds.setdefault(b.kind, [0, 0])
                k[0] += 1
                k[1] += b.nbytes
            rep["gpu_memory"] = {
                "kinds": {k: {"blocks": v[0], "GB": round(v[1] / 1e9, 3)} for k, v in kinds.items()},
                "lent": {str(o): [[hex(p), n] for p, n in r] for o, r in m.shared.items()},
                "placed": len(m.placed), "fences": len(m.fences), "c_reserve": m.c_reserve,
            }
        except Exception as e:
            rep["device_error"] = repr(e)
        with open(os.path.join(d, "report.json"), "w") as f:
            json.dump(rep, f, indent=1, default=str)
        ids = getattr(self, "last_prompt", None)
        if ids is not None:
            np.save(os.path.join(d, "prompt.npy"), np.asarray(ids, np.int32))
        return d

    def _fresh(self):
        self.cache = self.cache_cls(self.model.cfg, self.ctx)
        if self.dev is not None:
            self.dev.attach(self.cache)
        self.ids = []
        self.h_end = None
        self._host_n = 0

    # ---- the contexts (core/session.py, RowCache)

    def rows(self):
        """The arrays of the cache with a row for each position (or each block
        of 4: the keys of the blocks of the indexer), in a fixed order."""
        c = self.cache
        arrays = [a for kv in c.kv.values() for a in kv]
        arrays += list(getattr(c, "idx_k", {}).values()) + list(getattr(c, "idx_blk", {}).values())
        mc = getattr(self.dev, "mcache", None) if self.dev is not None else None
        if mc is not None:
            arrays += [a for kv in mc.kv.values() for a in kv]
        out = []
        for a in arrays:
            n0 = a.shape[0]
            per = 1 if n0 == c.max_len else (4 if n0 == c.max_len // 4 + 1 else 0)
            if not per:
                continue
            if self.dev is not None:
                out.append(BufferRows(self.dev.cache_dev.bufs[id(a)][1], per, a.nbytes // n0))
            else:
                out.append(HostRows(a, per))
        return out

    def reserve(self, n):
        """The rows below n are the cache's (not lent: DeviceCache.share_tail)."""
        if self.dev is not None:
            self.dev.cache_dev.share_tail(n, self.dev.cache_dev.before)

    def _state(self):
        """The arrays of the recurrent state: DeltaNet (conv, state) and the
        convolution of the n-gram layer. The keys and values and the keys of
        the indexer are per position: a later prompt writes them again."""
        c = self.cache
        return (list(c.conv.values()) + list(c.state.values())
                + list(getattr(c, "ple_conv", {}).values()))

    def _save(self, keys, logits, stream=None):
        """A point of the state after the tokens keys (logits: those of the
        last token, or None; stream: the stream of the model at the last
        token, for the MTP layer). A point at the same place goes."""
        state = []
        for a in self._state():
            h = np.empty_like(a)
            if self.dev is not None:
                self.dev.cache_dev.bufs[id(a)][1].download(h)
            else:
                h[...] = a
            state.append(h)
        ple = getattr(self.cache, "ple_ids", None)
        self.ctxs.point(keys, (state, None if ple is None else ple.copy(),
                               None if logits is None else logits.copy(),
                               None if stream is None else stream.copy()))

    def _restore(self, point, keys):
        """Go back to a point after keys (the rows of its context are on the
        device). Return its logits (or None)."""
        state, ple_ids, logits, self.h_end = point
        for a, h in zip(self._state(), state):
            if self.dev is not None:
                self.dev.cache_dev.bufs[id(a)][1].upload(h)
            else:
                a[...] = h
        if ple_ids is not None:
            self.cache.ple_ids = ple_ids.copy()
        self.cache.n = len(keys)
        self._host_n = 0
        self.ids = list(keys)
        return logits

    def _answer_cut(self, ids):
        """The position after the last <|im_start|>assistant\n of ids (the
        start of the answer), or 0. The template of the next turn writes the
        earlier answers in another form than the model wrote them (Qwen3.6
        drops the think part; Qwen3.8 has only the reasoning_content that
        the client sends back), so the next prompt differs from the cache
        from there."""
        if self.answer_head is None:
            self.answer_head = list(self.tokenizer.encode("<|im_start|>assistant\n"))
        h = self.answer_head
        m = len(h)
        for i in range(len(ids) - m, -1, -1):
            if list(ids[i:i + m]) == h:
                return i + m
        return 0

    def pair(self, a, b):
        """The runs of lane A (this engine: the model's state) and lane B (lanes[1]) at once
        (server/worker.py LaneScheduler): two verify groups (lanes.verify_pair) or two steps
        (lanes.step_pair). False: not a pair (a step and a verify group): each runs alone."""
        from reclank.models.qwen import lanes as LN
        lane = self.lanes[1].lane
        if len(a.tokens) >= 2 and len(b.tokens) >= 2:
            LN.verify_pair(self.dev, lane, a.tokens, a.pos, b.tokens, b.pos)
            return True
        if len(a.tokens) == 1 and len(b.tokens) == 1:
            LN.step_pair(self.dev, lane, a.tokens[0], a.pos, b.tokens[0], b.pos)
            return True
        return False

    def hit(self, prompt_ids):
        """What this lane's cache would give a prompt (RowCache.peek): (the tokens it holds, True
        when that is the context on this lane's device). On the model thread."""
        if self.cache is None:
            return 0, False
        spans = list(getattr(prompt_ids, "spans", ()) or ())
        keys = MD.keys(list(prompt_ids), spans) if spans else list(prompt_ids)
        return self.ctxs.peek(keys, lambda p: p[2] is not None, as_is=self.ids)

    def on(self):
        """The model with this engine's lane in place (Lane.view; lane A: as it is)."""
        import contextlib
        return self.lane.view() if self.lane is not None else contextlib.nullcontext(self.dev)

    def _prompt(self, ids, pos, media=None):
        """Read ids from pos. Return the logits of the last token. media: the
        spans of the images (cache positions)."""
        return _drive(self._prompt_co(ids, pos, media))

    def _prompt_co(self, ids, pos, media=None):
        """_prompt as a generator: with coop, a pause (DeviceOp) after each part of LANE_PART
        tokens, so the other lane runs between them."""
        kw = {"media": media} if media else {}
        part = LANE_PART if self.coop else 16384
        if self.dev is not None:
            for c0 in range(0, len(ids), part):
                if c0 and self.coop:
                    yield DeviceOp("pause")
                self.dev.prefill(ids[c0:c0 + part], pos=pos + c0, **kw)
            return np.asarray(self.dev.logits()).reshape(-1)
        h = None
        for c0 in range(0, len(ids), 16384):
            h = self.model.forward(ids[c0:c0 + 16384], self.cache, start_pos=pos + c0, **kw)
        return self.model.logits(h[-1:])[0]

    def _mtp_on(self):
        return (self.mtp > 0 and self.dev is not None and not self.cpu_decode
                and (getattr(self.dev, "has_mtp", False) or self.dflash is not None))

    def _mtp_rows(self, Hp, ids, pos):
        """The MTP layer on the tokens ids at pos.., with the streams of the
        model at the positions before them (Hp). Return the streams of the
        layer; dev.logits() then gives the draft of the last row."""
        if hasattr(self.dev, "mtp_rows"):
            return self.dev.mtp_rows(Hp, ids, pos)
        hm = None
        for c0 in range(0, len(ids), 256):
            hm = self.dev.mtp(Hp[c0:c0 + 256], ids[c0:c0 + 256], pos + c0)
        return hm

    def _prompt_mtp(self, ids, pos, media=None):
        """_prompt with the MTP layer: the rows of the prompt go to the cache
        of the MTP layer too. Return the logits of the last token and the
        stream of the model there."""
        return _drive(self._prompt_mtp_co(ids, pos, media))

    def _prompt_mtp_co(self, ids, pos, media=None):
        """_prompt_mtp as a generator (a pause between the parts with coop)."""
        if self.dflash is not None:
            # (the DFlash 2 drafter's context: the target's own programs write it; no stream to keep)
            logits = yield from self._prompt_co(ids, pos, media)
            return logits, np.zeros(1, np.float32)
        kw = {"media": media} if media else {}
        # (Qwen3.8-Flash: its hyper-connection streams; the models of QwenGPU: one; Hy4GPU: the head's input)
        hidden = getattr(self.dev, "mtp_width", 0) or self.dev.cfg.hidden_size * getattr(self.dev.cfg, "hc_count", 1)
        h0 = self.h_end if (pos > 0 and self.h_end is not None) else np.zeros(hidden, np.float32)
        logits = None
        step = LANE_PART if self.coop else 4096
        for c0 in range(0, len(ids), step):
            if c0 and self.coop:
                yield DeviceOp("pause")
            part = ids[c0:c0 + step]
            H = self.dev.prefill(part, pos=pos + c0, streams=True, **kw)
            if c0 + step >= len(ids):
                logits = np.asarray(self.dev.logits()).reshape(-1)
            Hp = np.concatenate([h0.reshape(1, -1), H[:-1]])
            self._mtp_rows(Hp, part, pos + c0)
            h0 = H[-1].copy()
        return logits, h0

    # ---- the device half (the GPU sharing: server/gpushare.py, docs/GPU_SWAP_PLAN.md 3.6)
    _load = None        # load: (opts, lanes, the image encoder's GPU mode)

    def can_release_device(self):
        """A GPU model with no expert device, and no image encoder whose room is held (reserve,
        lend)."""
        return (self.dev is not None and self._load is not None and getattr(self.dev, "xdev", None) is None
                and not (self.embedder is not None and self._load[2] in ("reserve", "lend"))
                and self.dflash is None)        # (the DFlash 2 drafter's programs are on the device's Mirror)

    def release_device(self):
        """Each lane's context to host memory (RowCache: a point at the end of its cache too, so
        the next turn goes on from it); the device half (dev, lane B) is then forgotten
        (runtime.close_all frees it), its host half kept for reload_device."""
        for e in self.lanes:
            with e.on():
                if e.cache is not None and e.ids:
                    e._save(list(e.ids), None, e.h_end)
                if e.ctxs.live is not None:
                    e.ctxs._store(e.ctxs.live)
                    e.ctxs.live = None
                e.cache, e.ids, e.h_end = None, [], None

    def reload_device(self):
        """The device half again: a QwenGPU of the host half (remake: the load's plan) and the
        load's start (_device_up); the contexts come back from host memory with the next prompts."""
        from reclank.backends.cuda.runtime import remake
        from reclank.models.base import reload_lanes
        self.dev = remake(self.dev)
        self.coop = False
        reload_lanes(self, lambda: _device_up(self))
        sch = getattr(self.worker, "lanes", None)
        if sch is not None:
            sch.engines = self.lanes            # (lane B's engine is a new one)

    def idle(self):
        """Between requests (server/worker.py: no job waits): the expert device's experts by the
        conversation (QwenGPU.refresh_experts)."""
        from reclank.backends.cuda.devices import idle_refresh
        idle_refresh(self.dev, "qwen")

    def generate(self, prompt_ids, max_tokens, sampler, eos_ids):
        n = len(prompt_ids)
        # for a crash report: the request as it ran
        self.last_prompt = list(prompt_ids)
        self.last_request = {"prompt_tokens": n, "max_tokens": int(max_tokens),
                             "cached_before": len(self.ids), "time": time.strftime("%H:%M:%S")}
        if n + 1 > self.ctx:
            raise ValueError("the prompt has %d tokens; the context is %d" % (n, self.ctx))
        max_tokens = min(max_tokens, self.ctx - n - 1)
        spans = list(getattr(prompt_ids, "spans", ()) or ())
        keys = MD.keys(list(prompt_ids), spans) if spans else list(prompt_ids)
        # The longest start of the prompt that the cache holds: the cache as
        # it is (the last prompt and its answer), or a point of a context
        # (brought to the device). A point with no logits must leave a token
        # to run.
        t0 = time.time()
        k, point = 0, None
        if self.cache is not None:
            k, point = self.ctxs.begin(keys, lambda p: p[2] is not None, as_is=self.ids)
        if k == 0:
            self._fresh()
        elif point is not None:
            logits = self._restore(point, keys[:k])
        self._host_n = min(self._host_n, k)
        # The M-RoPE positions of the prompt (the rows of an image), and of
        # the answer after it (also for a context that came back).
        self.cache.set_rope(MD.mrope_positions(n, spans))
        if k < n:
            # the state is not that of any keys until the prompt is read (a
            # request that fails here leaves only the points)
            self.ids = []
            ids = list(prompt_ids)
            cut = self._answer_cut(ids)
            mtp = self._mtp_on()
            if k < cut < n:
                # a point at the start of the answer, for the next turn
                if mtp:
                    _, self.h_end = yield from self._prompt_mtp_co(ids[k:cut], k, spans)
                else:
                    yield from self._prompt_co(ids[k:cut], k, spans)
                self._save(keys[:cut], None, self.h_end)
                k0 = cut
            else:
                k0 = k
            if mtp:
                logits, self.h_end = yield from self._prompt_mtp_co(ids[k0:], k0, spans)
            else:
                logits = yield from self._prompt_co(ids[k0:], k0, spans)
            self.ids = list(keys)
            self._save(keys, logits, self.h_end)
        dt = time.time() - t0
        self.last_cached = k
        self.last_request["cache_hit"] = k
        print("[qwen4] cache hit %d of %d prompt tokens (%.0f%%); new %d in %.1f s (%.0f tok/s); %s" % (
            k, n, 100.0 * k / n, n - k, dt, (n - k) / max(dt, 1e-9), self.ctxs.note(n, k)),
            file=sys.stderr, flush=True)
        sampler.reset(prompt_ids)
        force = self.think_force
        # --wrap-left: the token of the answer from which fewer than that
        # many positions of the context are left (when max_tokens gets there)
        left, wrap_at = self.wrap_left, None
        room = self.ctx - n - 1
        if left > 0 and max_tokens > room - left:
            wrap_at = max(1, room - left + 1)
        guard = ThinkGuard.of(prompt_ids, self.tokenizer.t.special, eos_ids,
                              think_budget(self.think_budget, max_tokens, len(force)),
                              force, wrap_at, self.wrap_think, self.wrap_answer, self.ends_line)
        sampler.guard = guard
        try:
            yield from self._decode(logits, n, max_tokens, sampler, eos_ids)
        finally:
            sampler.guard = None
            report(guard, "qwen4", self.wrap_left)

    def _decode(self, logits, n, max_tokens, sampler, eos_ids):
        pos, count, t0 = n, 0, time.time()
        if self._mtp_on() and self.h_end is not None:
            s0 = list(self.mtp_stats)
            seen = [0]
            try:
                yield from relay(self._decode_mtp(logits, n, max_tokens, sampler, eos_ids),
                                 lambda _t: seen.__setitem__(0, seen[0] + 1))
            finally:
                count = seen[0]
                dt = time.time() - t0
                dr, ac = self.mtp_stats[0] - s0[0], self.mtp_stats[1] - s0[1]
                print("[qwen4] decode %d tokens in %.1f s (%.2f tok/s); MTP %d of %d drafts "
                      "(%.0f%%); %d tokens in the cache" % (
                          count, dt, count / max(dt, 1e-9), ac, dr, 100.0 * ac / max(dr, 1),
                          len(self.ids)), file=sys.stderr, flush=True)
            return
        host = self.cpu_decode and self.dev is not None
        if host:
            # the rows of the prompt that the host arrays lack, and the state, to them
            self.dev.cache_dev.sync(self._host_n, n, up=False)
        try:
            while count < max_tokens:
                token = sampler.fixed(sampler(logits))
                count += 1
                yield token
                if token in eos_ids or count >= max_tokens:
                    break
                logits = yield from self._step_co(token, pos)
                self.ids.append(token)
                pos += 1
        finally:
            if host:
                # the rows of the answer and the state back to the device
                self.reserve(pos)
                self.dev.cache_dev.sync(n, pos, up=True)
                self._host_n = pos
            dt = time.time() - t0
            print("[qwen4] decode %d tokens in %.1f s (%.2f tok/s%s); %d tokens in the cache" % (
                count, dt, count / max(dt, 1e-9), " on the CPU" if host else "", len(self.ids)),
                file=sys.stderr, flush=True)

    def _decode_mtp(self, logits, n, max_tokens, sampler, eos_ids):
        """The tokens of the answer with MTP drafts (see the module text):
        the loop of reclank.core.speculative, with the sampler of the plain
        decode (mtp_accept "in_set" keeps drafts that its settings allow)."""
        from reclank.core.speculative import QwenMTPDrafter, QwenTarget, stream
        if max_tokens <= 0:
            return
        tok = int(sampler(logits))

        def on_commit(tokens, H):
            # the cache keeps these tokens; the stream of the last is the
            # input of the MTP layer for the next token (h_end)
            self.ids.extend(tokens)
            self.h_end = H[-1].copy()

        # the MTP layer runs the rows of the tokens the model keeps; flush:
        # those of all but the last token at the end (the next prompt goes on
        # from there)
        if self.dflash is not None:
            from reclank.models.qwen.dflash2 import DFlash2Drafter
            drafter = DFlash2Drafter(self.dflash)
        else:
            drafter = QwenMTPDrafter(self.dev, flush_rows=True, stop=self.mtp_stop)
            drafter.observe([tok], self.h_end.reshape(1, -1), n)
        st = {}
        try:
            yield from stream(QwenTarget(self.dev, on_commit, coop=self.coop), drafter, tok, None, n,
                              self.mtp_adapt or self.mtp,
                              sampler, eos_ids, max_tokens, st, room=lambda p: self.ctx - p - 2)
        finally:
            self.mtp_stats[0] += st.get("drafts", 0)
            self.mtp_stats[1] += st.get("accepted", 0)

    def _step_co(self, token, pos):
        """_step as a generator: with coop the scheduler runs the step (a DeviceOp)."""
        if not (self.coop and self.dev is not None):
            return self._step(token, pos)
        yield DeviceOp("run", [token], pos)
        return np.asarray(self.dev.logits()).reshape(-1)

    def _step(self, token, pos):
        if self.dev is not None and not self.cpu_decode:
            self.dev.step(token, pos)
            return np.asarray(self.dev.logits()).reshape(-1)
        return self.model.logits(self.model.forward([token], self.cache, start_pos=pos))[0]


def _device_up(eng):
    """The start of the device half (the load; a reload after a release: the same steps, so the
    same state as a fresh server's): lane B, the cache and the programs of a prompt now (so the first
    request does not wait for them and a context that does not fit fails here), the MTP layer's
    programs, a warm pair of the lanes."""
    opts, nl, _mode = eng._load
    dev, tok = eng.dev, eng.tokenizer
    if nl > 1:
        _lanes_up(eng, opts)
    eng._fresh()
    if dev is not None:
        eng._prompt(tok.encode("<|im_start|>user\nHello<|im_end|>\n") * 160, 0)
        eng._fresh()
        if eng.mtp and eng.dflash is not None:
            # DFlash 2: its programs and the verify groups of each count (a selector's stop ends rounds early)
            from reclank.core.speculative import QwenTarget, greedy_pick, stream
            from reclank.models.qwen.dflash2 import DFlash2Drafter
            ids = tok.encode("<|im_start|>user\nName three colors.<|im_end|>\n<|im_start|>assistant\n")
            for k in range(1, eng.mtp + 1):
                dev.prefill(ids)
                t0 = int(np.argmax(np.asarray(dev.logits()).reshape(-1)))
                list(stream(QwenTarget(dev), DFlash2Drafter(eng.dflash), t0, None, len(ids), k, greedy_pick,
                            (), 16, {}, room=lambda p: dev.cache.max_len - p - 2))
                eng._fresh()
        elif eng.mtp and hasattr(dev, "mtp"):
            # the verify groups and the MTP layer's programs too (built at the first reply with
            # drafts, it ran at 47.7 tok/s against 62.2 after on FP4-Local)
            from reclank.models.qwen.gpu38 import generate_mtp_gpu
            # (each count of AdaptiveDrafts, or of a round that the stop ends early: its verify group's programs)
            for k in (eng.mtp_adapt.ks if eng.mtp_adapt else range(1, eng.mtp + 1) if eng.mtp_stop > 0 else [eng.mtp]):
                generate_mtp_gpu(dev, tok.encode("<|im_start|>user\nName three colors.<|im_end|>\n"
                                                 "<|im_start|>assistant\n"), 32, draft=k)
                eng._fresh()
    if nl > 1:
        _lanes_warm(eng, tok)


def _lanes_up(eng, opts):
    """--lanes 2: lane B (models/qwen/lanes.py Lane: a second decode of the model, its own cache)
    and its engine, which shares the contexts in host memory with lane A's; both hand their runs
    to the scheduler of the server (coop)."""
    from reclank.models.qwen.lanes import Lane
    t0 = time.time()
    lane = Lane(eng.dev)
    eb = QwenEngine(eng.model, eng.dev, eng.tokenizer, eng.ctx, eng.cache_cls,
                    contexts=eng.ctxs.max_contexts, contexts_gb=eng.ctxs.max_bytes / 1e9)
    for k in ("worker", "think_budget", "wrap_left", "crash_dir", "wrap_think", "wrap_answer",
              "think_force", "ends_line", "mtp", "embedder", "image_budget", "video_budget", "video_frames"):
        setattr(eb, k, getattr(eng, k))
    eb._media_rows = eng._media_rows
    eb.lane, eb.index = lane, 1
    eb.ctxs.name = "qwen4 B"
    eb.ctxs.share_with(eng.ctxs)
    eng.lanes = eb.lanes = [eng, eb]
    eng.coop = eb.coop = True
    with eb.on():
        eb._fresh()
    # its verify groups of each size now (the first of each runs alone)
    for t in range(2, eng.mtp + 2):
        lane.verify_prog(t)
    print("lane B: %d positions, its programs in %.0f s" % (eng.ctx, time.time() - t0), flush=True)


def _lanes_warm(eng, tok):
    """Two short answers at once through the scheduler of the lanes (server/worker.py): the first
    runs of lane B's programs, and a check of the pairs."""
    import queue
    import threading
    from reclank.core.sampling import Sampler
    from server.worker import LaneScheduler
    t0 = time.time()
    sch = LaneScheduler(eng.lanes)
    qs = []
    for i, text in enumerate(("Name three colors.", "Count from one to five.")):
        e = eng.lanes[i]
        ids = tok.encode("<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" % text)
        q = queue.Queue()
        sch.admit(i, (lambda e=e, ids=ids: e.generate(ids, 48, Sampler(temperature=0.0), e.stop_ids())),
                  q, threading.Event())
        qs.append(q)
    errs = []
    while sch.busy():
        sch.tick(errs.append)
    if errs:
        raise errs[0]
    outs = []
    for q in qs:
        out = []
        while not q.empty():
            kind, v = q.get()
            if kind == "item":
                out.append(v)
        outs.append(tok.decode(out))
    for e in eng.lanes:
        with e.on():
            e._fresh()
    print("lanes: a warm pair in %.1f s (%d pairs, %d runs alone): %r / %r" % (
        time.time() - t0, sch.pairs, sch.solos, outs[0][:40], outs[1][:40]), flush=True)


def _drive(gen):
    """Run a generator of _prompt_co to its end (its pauses go nowhere); return its value."""
    while True:
        try:
            op = next(gen)
        except StopIteration as stop:
            return stop.value
        assert op.kind == "pause", op


def dense_label(model):
    """The form of the dense matrices for the banner: bf12 for a file of
    convert_q8_gguf.py --dense bf12 (Qwen4CPU.K keeps them unless
    RECLANK_DENSE is q8, rq8 or bf16), else the dense mode of the model."""
    g = getattr(model, "g", None)
    mode = os.environ.get("RECLANK_DENSE", "bf12")
    if g is not None and mode not in ("q8", "bf16") and any(
            t == 57 for _d, t, _o in g.tensors.values()):
        return "rq8" if mode == "rq8" else "bf12"
    return getattr(model, "dense", "-")


def load(opts, meta, worker=None):
    """Load a Qwen model with the server options (server/options.py), on the
    model thread. Return (engine, defaults)."""
    np.seterr(over="ignore")
    if getattr(opts, "moe_rows", None):
        os.environ["RECLANK_GPU_MOE_ROWS"] = opts.moe_rows      # (read as the programs compile)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    path = opts.model if os.path.isabs(opts.model) else os.path.join(root, opts.model)
    arch = meta.get("general.architecture")
    # a checkpoint directory (the original Qwen3.8 in the weightkeeper): its
    # template and tokenizer inside it
    here = path if os.path.isdir(path) else os.path.dirname(path)
    if os.path.isdir(os.path.join(here, "tokenizer-compat")) and not os.path.exists(
            os.path.join(here, "tokenizer.json")):
        here = os.path.join(here, "tokenizer-compat")     # Qwen4's checkpoint
    if os.path.isdir(path) and meta.get("model_type") in ("qwen4_exp", "qwen4_moe"):
        arch = "qwen4exp"
    if os.path.isdir(path) and meta.get("model_type") == "qwen3_5":
        arch = "qwen35"         # an EXL3 directory (Qwen3.8-27B: QwenEXL3Program)
    if os.path.isdir(path) and meta.get("model_type") == "qwen3_5_moe":
        arch = "qwen35moe"      # an NVFP4 checkpoint of ModelOpt (Qwen3.6-35B-A3B: QwenGGUFProgram on it)
    template = opts.template or os.path.join(here, "chat_template.jinja")
    text = None
    if not os.path.exists(template):
        if "tokenizer.chat_template" in meta:
            text = meta["tokenizer.chat_template"]          # the template of the GGUF
        else:
            template = os.path.join(root, "models/Qwen3.8-Flash-Next-NVFP4/chat_template.jinja")
    tpath = opts.tokenizer or os.path.join(here, "tokenizer.json")
    if not os.path.exists(tpath) and os.path.isfile(path):
        # a GGUF file alone (LiquidAI's LFM2.5 GGUF): the tokenizer of its metadata
        from reclank.formats.gguf import GGUF, bpe_tokenizer_data
        data = bpe_tokenizer_data(GGUF(path, stage=False))
        if data is not None:
            tpath = data
    tok = QwenTok(tpath, template, text)
    if qwen4_chat(meta):
        from reclank.models.qwen.encoding4 import Qwen4Encoder
        tok.encoder = Qwen4Encoder(tok.t)
    if opts.mmproj and arch not in ("qwen35moe", "qwen4exp"):
        raise ValueError("--mmproj: %s has no image input" % arch)
    gpu = opts.backend != "cpu"
    if getattr(opts, "resident", False):
        raise SystemExit("--resident: the Gemma models only for now (the Qwen experts stay in "
                         "HotCache; --hot-gb sets their memory)")
    # Qwen4: 262144 by default (30.1 KB a token, 7.9 GB: docs/QWEN4_PLAN.md)
    ctx = opts.ctx or (262144 if tok.encoder is not None else 98304)
    image_budget = opts.image_budget or 1024
    print("loading %s ..." % path, flush=True)
    t0 = time.time()
    dev = None
    mode = opts.mmproj_gpu or "auto"
    if mode == "auto":
        # Qwen4: the encoder on the GPU, its 1.56 GB lent to the experts between images (an image
        # of 768 tokens 0.6 s; 30 hot experts a layer in place of 38, decode 70 -> 65 tok/s)
        mode = "keep" if arch == "qwen35moe" else "lend" if tok.encoder is not None else "off"
    embedder = None
    placeholder = None
    if opts.mmproj and mode == "lend" and gpu:
        # the room of the encoder: measured, then held by a placeholder
        # while the model sizes its hot experts, then lent to the model
        from reclank.backends.cuda.gpumm import Buffer
        from reclank.models.qwen.vision import QwenEmbedder
        t1 = time.time()
        embedder = QwenEmbedder(opts.mmproj, gpu=True)
        lent = embedder.lend_gpu(max(image_budget, 1120))
        placeholder = Buffer(lent, "lend", "encoder")
        print("image encoder: %.2f GB of the GPU for images of at most %d tokens, lent to "
              "the experts between them (%.0f s)" % (lent / 1e9, embedder.budget_max,
                                                    time.time() - t1), flush=True)
    if opts.mmproj and mode == "reserve" and gpu:
        # the room of the encoder first: the hot experts are sized with the
        # memory that is free after it
        from reclank.models.qwen.vision import QwenEmbedder
        t1 = time.time()
        embedder = QwenEmbedder(opts.mmproj, gpu=True)
        held = embedder.reserve_gpu(max(image_budget, 1120))
        print("image encoder: %.2f GB of the GPU reserved (images of at most %d tokens) "
              "in %.0f s" % (held / 1e9, embedder.budget_max, time.time() - t1), flush=True)
    nl = max(1, int(getattr(opts, "lanes", 1) or 1))
    if nl > 2:
        raise SystemExit("--lanes: 1 or 2")
    if nl > 1 and (not gpu or arch in ("qwen35moe", "lfm2moe", "qwen35")):
        raise SystemExit("--lanes 2: Qwen3.8-Flash-Next on the GPU only")
    if arch in ("qwen35moe", "lfm2moe", "qwen35"):
        # LFM2-MoE (lfm2moe) runs on the Qwen3.5 classes (qwen35.py, cfg.family
        # "lfm2"), and the dense models (qwen35: Qwen3.8-27B, a GGUF of
        # convert_qwen35_dense_gguf.py or an EXL3 directory) with no experts
        from reclank.models.qwen.qwen35 import QwenCache, QwenEXL3Program, QwenGGUFProgram
        model = QwenEXL3Program(path) if os.path.isdir(path) and arch == "qwen35" else QwenGGUFProgram(path)
        cache_cls = QwenCache
        if gpu:
            from reclank.models.qwen.gpu35 import QwenGPU
            dfl = None
            if getattr(opts, "drafter", None) and opts.mtp != 0:
                # --drafter: the DFlash 2 drafter of the dense model (a GGUF of z-lab's Qwen3.8-27B-DFlash2;
                # models/qwen/dflash2.py) or its DSpark drafter (a GGUF of convert_dspark_gguf.py from
                # RedHatAI's; models/qwen/dspark.py): its context written by the model's programs, so made
                # before them
                from reclank.models.qwen.dflash2 import DFlash2GPU, is_dflash2
                from reclank.models.qwen.dspark import DSparkGPU, is_dspark
                if arch != "qwen35" or not (is_dflash2(opts.drafter) or is_dspark(opts.drafter)):
                    raise SystemExit("--drafter: a DFlash 2 or DSpark GGUF of the dense Qwen3.8-27B (%s)"
                                     % opts.drafter)
                if nl > 1:
                    raise SystemExit("--drafter: one lane")
                dfl = (DSparkGPU if is_dspark(opts.drafter) else DFlash2GPU)(opts.drafter, model)
            # LFM2: the hot experts leave room for the cache of ctx tokens
            dev = QwenGPU(model, hot_gb=opts.hot_gb, ctx=ctx if arch == "lfm2moe" else None,
                          mtp=opts.mtp != 0 and dfl is None, dflash=dfl)
            if dfl is not None:
                dfl.bind(dev)
    else:
        from reclank.models.qwen.qwen38 import Qwen4Cache, Qwen4CPU
        model, cache_cls = Qwen4CPU(path, experts=opts.experts), Qwen4Cache
        if gpu:
            from reclank.models.qwen.gpu38 import Qwen4GPU
            from reclank.runtime import moe_parts
            # the weightkeeper's experts whole on each node: a team of the cold experts on each node
            if moe_parts.default_on(model.g):
                print("the cold experts: a team on each NUMA node (RECLANK_GPU_PARTS=0 for one team)",
                      flush=True)
            # (the hot experts leave room for the cache of each lane)
            dev = Qwen4GPU(model, hot_gb=opts.hot_gb, ctx=ctx * nl)
            if placeholder is not None:
                placeholder.free()
                dev.lend_warm(lent)
    eng = QwenEngine(model, dev, tok, ctx, cache_cls, contexts=getattr(opts, "contexts", 4),
                     contexts_gb=getattr(opts, "contexts_gb", 16.0))
    eng.worker = worker
    if arch in ("qwen35moe", "lfm2moe", "qwen35") and dev is not None:
        # (QwenGPU: its cache is the host QwenCache's arrays, which the CPU's model runs on too)
        from reclank.backends.cuda.runtime import caps
        sms = caps().get("sm_count", 0)
        env = os.environ.get("RECLANK_QWEN_CPU_DECODE")
        eng.cpu_decode = env == "1" if env else 0 < sms < SLOW_CARD_SMS
    eng.think_budget = max(0, opts.think_budget)
    eng.wrap_left = max(0, opts.wrap_left)
    eng.crash_dir = opts.crash_dir
    eng.wrap_think = tok.encode(WRAP_THINK)
    eng.wrap_answer = tok.encode(WRAP_ANSWER)
    eng.think_force = tok.encode(THINK_CLOSE)
    eng.ends_line = newline_test(tok.decode)
    # MTP is on by default (3 drafts) with the layer: on the 2-socket Xeon
    # and the 3090 with the RQ8_0 file, 1 draft was best (greedy 27.7 ->
    # 30.4 tok/s; 2 or 3 drafts 29.6 and 29.0); with the MIX-BF12 file, the
    # BF12 verify groups on the tensor cores (k_kq_bf12_tc) and int16
    # experts, team 24 on a hot day: plain 16.2, 1 draft 19.7, 2 drafts
    # 21.4, 3 drafts 22.1 tok/s
    # The dense models (qwen35: Qwen3.8-27B, Unsloth's UD files): up to 6 drafts a round, ending at a product of
    # their probabilities under 0.8 (speculative.QwenMTPDrafter stop). Tokens a second, the mean of 256 tokens
    # of code, a story and a summary of 2110 tokens on the 3090 (the plain tokens in each): UD-Q4_K_XL plain
    # 21.6, 2 / 3 drafts 34.4 / 34.9, stop 0.7 / 0.8 / 0.9 of 6 35.9 / 35.9 / 35.5, AdaptiveDrafts of 1 .. 6
    # 33.4; UD-IQ3_XXS 27.4, 44.6 / 46.2, 46.9 / 47.2 / 46.7, 43.7. RECLANK_MTP_STOP overrides the stop.
    from reclank.core.speculative import mtp_stop
    dense = arch == "qwen35"
    mtp = (6 if dense else 3) if opts.mtp is None else opts.mtp
    eng.mtp = mtp if getattr(dev, "has_mtp", False) else 0
    eng.mtp_stop = mtp_stop(0.8 if dense else 0.0)
    dfl = getattr(dev, "dflash", None)
    if dfl is not None and hasattr(dfl, "drafts"):
        # DSpark: the 8 drafts of its block, a round's ending at a product of their confidences under the stop
        # (RECLANK_DSPARK_STOP; dspark.STOP)
        eng.dflash = dfl
        eng.mtp = min(dfl.drafts, dfl.drafts if opts.mtp is None else opts.mtp)
    elif dfl is not None:
        # DFlash 2: the 7 slots of its block, the selector's stop 0.5 (RECLANK_DFLASH_STOP; check_dflash2.py on
        # UD-Q4_K_XL: 0 / 0.3 / 0.5 / 0.75 32.0 / 32.3 / 33.5 / 32.9 tok/s with the Q4_K_M drafter)
        eng.dflash = dfl
        eng.mtp = min(dfl.block - 1, 7 if opts.mtp is None else opts.mtp)
        dfl.stop = float(os.environ.get("RECLANK_DFLASH_STOP") or 0.5)
    if eng.mtp > 1 and os.environ.get("RECLANK_MTP_ADAPT") == "1":
        # each round the count of 1 .. --mtp with the most tokens a second (speculative.AdaptiveDrafts: the
        # acceptance of the recent rounds and the measured time of each count), one for all the replies
        from reclank.core.speculative import AdaptiveDrafts
        eng.mtp_adapt = AdaptiveDrafts(range(1, eng.mtp + 1), start=min(2, eng.mtp))
    if opts.mtp and not eng.mtp:
        print("--mtp: the model has no MTP layer on the GPU; plain steps", file=sys.stderr, flush=True)
    if opts.mmproj:
        from reclank.models.qwen.vision import QwenEmbedder
        t1 = time.time()
        if embedder is not None:
            eng.embedder = embedder
        else:
            eng.embedder = QwenEmbedder(opts.mmproj,
                                        gpu=dev is not None and mode not in ("off", "reserve", "lend"))
            eng.embedder.keep_gpu = mode == "keep"
            if mode == "keep":
                eng.embedder.warm()
        eng.image_budget = image_budget
        eng.video_budget = opts.video_budget or 128
        eng.video_frames = opts.video_frames or 32
        print("image encoder %s (%s) in %.0f s" % (
            opts.mmproj, ("GPU, " + mode) if eng.embedder.gpu else "CPU", time.time() - t1), flush=True)
    eng._load = (opts, nl, mode)
    _device_up(eng)
    # from here on, an OpenMP team outside the planned ones is reported
    # (reclank.backends.cpu.cops.team_warn: RECLANK_TEAM_WARN, default 5 threads); not with
    # the decode on the CPU, whose teams run while the GPU waits
    from reclank.backends.cpu import cops as _cops
    if not eng.cpu_decode:
        _cops.team_warn()
    thinking = opts.thinking or "medium"
    think = {"auto": "medium", "on": "xhigh", "high": "xhigh"}.get(thinking, thinking)
    defaults = {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "max_tokens": 4096,
                "model_id": "qwen3.8-flash-next", "thinking": None if think == "off" else think}
    if tok.encoder is not None:
        # Qwen4 (README: the think mode 1.0, top_p 0.95, top_k 20); its levels xhigh, high
        # (its default, and medium's), low
        think = thinking = EFFORT4.get(thinking) or "off"
        defaults.update(temperature=1.0, top_k=20, top_p=0.95, model_id="qwen4-35b-a3b",
                        thinking=None if think == "off" else think)
    if arch == "lfm2moe":
        # the settings of the model card (generation_config.json); the
        # template always opens a think part
        defaults.update(temperature=0.1, top_k=50, top_p=None, repetition_penalty=1.05,
                        model_id="lfm2.5-24b-a2b", max_tokens=8192)
    if arch == "qwen35":
        # Qwen3.8-27B (generation_config.json: 1.0, top_k 20, top_p 0.95)
        defaults.update(temperature=1.0, top_k=20, top_p=0.95, model_id="qwen3.8-27b")
    print("ready in %.0f s: dense %s, context %d%s%s%s; thinking %s" % (
        time.time() - t0, dense_label(model), ctx, " in each of %d lanes" % nl if nl > 1 else "",
        ", %d hot experts in each layer" % dev.n_slots if dev else "",
        "; the decode on the CPU (a card of %d SMs)" % sms if eng.cpu_decode else "", thinking), flush=True)
    return eng, defaults

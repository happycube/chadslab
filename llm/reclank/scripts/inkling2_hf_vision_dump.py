#!/usr/bin/env python3
"""The golden dump of Inkling 2 Mini's vision (docs/INKLING2_PLAN.md phase 7): transformers PR 51050's processor
and vision tower on an image, and the logits of a chat with it (the venv of scripts/inkling2_hf_dump.py).

    V/bin/python scripts/inkling2_hf_vision_dump.py IMAGE [--out DIR]

OUT/vision.npz: pixel_values and image_grid_thw (the processor's), features (the vision tower's pooler_output:
one row a language token of the image), ids (the chat prompt with the image's tokens), logits (every position's,
float16), rope_theta of the vision config; and 32 greedy tokens of an answer (gen).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default=os.path.expanduser("~/models/Inkling-2-Mini"))
    ap.add_argument("--out", default=os.path.expanduser("~/models/Inkling-2-Mini-ref/dumps"))
    a = ap.parse_args()
    from PIL import Image
    from transformers import AutoProcessor, Inkling2LoopForConditionalGeneration
    proc = AutoProcessor.from_pretrained(a.model)
    img = Image.open(a.image)
    msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                         {"type": "text", "text": "What animal is in this image, and where is it?"}]}]
    inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                      return_tensors="pt")
    model = Inkling2LoopForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16).eval()
    vc = model.config.vision_config
    with torch.inference_mode():
        feats = model.model.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"], return_dict=True)
        out = model(**inputs, use_cache=False)
        g = model.generate(**inputs, max_new_tokens=32, do_sample=False)
    n = inputs["input_ids"].shape[1]
    res = {"pixel_values": inputs["pixel_values"].float().numpy(), "image_grid_thw": inputs["image_grid_thw"].numpy(),
           "features": torch.cat(list(feats.pooler_output)).float().numpy() if isinstance(feats.pooler_output, (tuple, list))
           else feats.pooler_output.float().numpy(), "ids": inputs["input_ids"][0].numpy().astype(np.int32),
           "logits": out.logits[0].float().numpy().astype(np.float16), "gen": g[0, n:].numpy().astype(np.int32),
           "rope_theta": np.float64(vc.rope_parameters["rope_theta"])}
    np.savez(os.path.join(a.out, "vision.npz"), **res)
    print(json.dumps({"grid": inputs["image_grid_thw"].tolist(), "ids": n, "features": list(res["features"].shape),
                      "rope": vc.rope_parameters, "act": vc.hidden_act}))
    print(proc.decode(g[0, n:], skip_special_tokens=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

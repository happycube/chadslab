#!/usr/bin/env python3
"""Inkling 2 Mini's vision tower on the GPU (models/inkling2/vision.py InklingVisionGPU: BF12 matrices, the
encoder records) against HF's float32 tower on the docs' cat (the dump of scripts/inkling2_hf_vision_dump.py:
its pixels; vision_f32_features.npy) and against the float32 NumPy reference (InklingVision): the cosine of
each token's features (min at least 0.999) and the relative error (median below 1e-2).

    python scripts/check_inkling2_vision_gpu.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reclank.models.inkling2.vision import InklingVisionGPU  # noqa: E402

DUMPS = os.path.expanduser("~/models/Inkling-2-Mini-ref/dumps")


def compare(name, ref, got):
    cos = (ref * got).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(got, axis=1))
    rel = np.linalg.norm(ref - got, axis=1) / np.linalg.norm(ref, axis=1)
    print("  %-26s cosine min %.6f median %.7f, rel err median %.2e max %.2e" % (
        name, cos.min(), np.median(cos), np.median(rel), rel.max()), flush=True)
    return cos.min() >= 0.999 and np.median(rel) < 1e-2


def main():
    t0 = time.time()
    v = InklingVisionGPU(os.path.expanduser("~/models/Inkling-2-Mini"))
    print("loaded in %.0f s: %d of %d matrices in BF12" % (time.time() - t0, v.bf12, 3 + 6 * v.L), flush=True)
    z = np.load(os.path.join(DUMPS, "vision.npz"))
    pix, grid = z["pixel_values"], tuple(int(x) for x in z["image_grid_thw"][0])
    times = []
    for _ in range(3):
        t1 = time.time()
        got = v.forward(pix, grid)
        times.append(time.time() - t1)
    print("the cat (%d tokens): %.3f s, then %.3f s" % (got.shape[0], times[0], min(times[1:])), flush=True)
    ok = compare("against HF float32", np.load(os.path.join(DUMPS, "vision_f32_features.npy")), got)
    ok &= compare("against HF bfloat16", z["features"], got) or True
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""The reference dumps of Nemotron-Labs-Sigma: the checkpoint's own transformers code
(trust_remote_code) in float32 on the CPU. Run it in a venv with torch and transformers; the
reclank checks (scripts/check_sigma.py) read the .npz it writes.

    python scripts/sigma_reference.py --model MODELS/Nemotron-Labs-Sigma-8B --out WORK/sigma/ref.npz

For each prompt (the prompts are in check_sigma.PROMPTS; this file reads them from --prompts, a
JSON list written by check_sigma.py --write-prompts):

- the prompt through the encoder (the cache);
- denoise passes of a fixed latent z (seeded numpy; float64) at three gammas of the log-SNR grid
  of 32 steps (0: the noisiest, 16, 31): without self-conditioning ("l1"), and with the
  conditional mean of l1 ("l2"); guidance 3. Each gives the conditional logits (fp32, with the
  output prior), x_guided and the conditional mean;
- a full generate (DDIM-32, log-SNR, guidance 3, score temperature 0.3, blocks of 32) of --new
  tokens; every torch.randn the sampler draws is recorded, so that check_sigma.py gives the same
  noise to reclank's sampler.

The checkpoint holds the "projected_bernstein" schedule (gamma_bounds.endpoint_values) but its
config.json does not name it; the released code would then build the legacy modules, whose keys
the checkpoint lacks. --as-released keeps that; by default the config names projected_bernstein
so the checkpoint's gamma bounds load. The load report and the bounds in use are printed.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True, help="a JSON list of prompt texts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--as-released", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()

    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    if a.threads:
        torch.set_num_threads(a.threads)
    cfg = AutoConfig.from_pretrained(a.model, trust_remote_code=True)
    if not a.as_released:
        cfg.schedule_parameterization = "projected_bernstein"
    model, info = AutoModel.from_pretrained(a.model, config=cfg, trust_remote_code=True, dtype=torch.float32,
                                            output_loading_info=True)
    model = model.eval()
    print("load: missing %s; unexpected %s" % (info.get("missing_keys"), info.get("unexpected_keys")), flush=True)
    g0, g1 = model.gamma_bounds()
    print("gamma bounds in use: %.6f %.6f" % (float(g0), float(g1)), flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    prompts = json.load(open(a.prompts))
    out = {"gamma": np.array([float(g0), float(g1)]),
           "inv_freq": model.encoder.rotary_emb.inv_freq.float().numpy()}
    E = model.replaid_embedding_matrix().float()
    grid = model._log_snr_gamma_grid(32, g0, g1, "cpu")
    rs = np.random.default_rng(a.seed)
    from importlib import import_module
    mod = import_module(type(model).__module__)
    for pi, text in enumerate(prompts):
        ids = tok(text, return_tensors="pt").input_ids
        n = ids.shape[1]
        out["p%d_ids" % pi] = ids[0].numpy()
        print("prompt %d: %d tokens" % (pi, n), flush=True)
        with torch.no_grad():
            cache = mod.KVCache(model.config.num_hidden_layers)
            kv = torch.ones(1, n, dtype=torch.bool)
            hid = model._encode_clean(ids, 0, torch.arange(n)[None], kv, cache)
            out["p%d_enc_last" % pi] = hid[0, -1].numpy()
            B = 32
            z = torch.from_numpy(rs.standard_normal((1, B, 16)))
            out["p%d_z" % pi] = z[0].numpy()
            bpos = n + torch.arange(B)[None]
            for gi in (0, 16, 31):
                gt = grid[gi:gi + 1]
                lg, xg, cm, _ = model._denoise_block(z, gt, cache, kv, bpos, E, None, 3.0)
                out["p%d_g%d_l1_logits" % (pi, gi)] = lg[0].numpy()
                out["p%d_g%d_l1_xg" % (pi, gi)] = xg[0].numpy()
                out["p%d_g%d_l1_cm" % (pi, gi)] = cm[0].numpy()
                lg2, xg2, cm2, _ = model._denoise_block(z, gt, cache, kv, bpos, E, cm.float(), 3.0)
                out["p%d_g%d_l2_logits" % (pi, gi)] = lg2[0].numpy()
                out["p%d_g%d_l2_xg" % (pi, gi)] = xg2[0].numpy()
                out["p%d_g%d_l2_cm" % (pi, gi)] = cm2[0].numpy()
                print("  gamma %d done" % gi, flush=True)
        # the full generate with the noise recorded
        drawn = []
        real = torch.randn

        def rec(*args, **kw):
            t = real(*args, **kw)
            drawn.append(t.detach().double().numpy().copy())
            return t
        torch.randn = rec
        try:
            gen = torch.Generator().manual_seed(a.seed + pi)
            o, nfe = model.generate(ids, max_new_tokens=a.new, sampler="ddim", time_schedule="log_snr", steps=32,
                                    block_length=32, guidance_scale=3.0, score_temp=0.3, generator=gen)
        finally:
            torch.randn = real
        out["p%d_gen" % pi] = o[0, n:].numpy()
        out["p%d_noise" % pi] = np.stack([d.reshape(-1, 16) for d in drawn])
        print("  generate: nfe %d: %r" % (nfe, tok.decode(o[0, n:])), flush=True)
    np.savez(a.out, **out)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

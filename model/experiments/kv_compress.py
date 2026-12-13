"""Reasoning compression: what the S1 KV-cache engine does to a trained model.

Long reasoning traces make the KV cache, not the weights, the dominant
memory and bandwidth cost of decoding.  S1's Reasoning Compression Engine
(RCE) stores the cache in the S1 block format and shrinks it as tokens age:

  precision tiering   newest tokens in INT8, older in INT4, oldest in INT2S
                      (each a 16-element block + one UE5M3 scale byte)
  rotation            16-point Hadamard on K and V along head_dim before
                      compression (Q is rotated on the fly, V rotated back)
  eviction            keep a token budget per head chosen by accumulated
                      attention mass (always keeping a recent window)

This script loads the FP32 byte-level model from train_charlm.py and
evaluates validation loss with the cache emulated exactly per (query, key)
age, then reports quality vs stored bits per cached element.

Usage: python model/experiments/kv_compress.py      (needs results/charlm_fp32.pt)
Writes results/kv_compress.md / .json
"""

import json
import math
import os
import sys

import torch
import torch.nn.functional as F

from common import RESULTS, batches, load_checkpoint, load_corpus, pick_device
from s1 import fakequant as fq

CTX = 256
SCALE_BITS = 8 / 16      # one UE5M3 byte per 16-element block
BITS = {"bf16": 16.0, "int8": 8 + SCALE_BITS, "int4": 4 + SCALE_BITS, "int2s": 2 + SCALE_BITS}


def compress(x, elem, rotate):
    """Fake-compress K or V (B,H,T,hd) along head_dim, in the rotated basis."""
    if elem == "bf16":
        return x.to(torch.bfloat16).float()
    if rotate:
        x = fq.rotate(x, -1)
    return fq.quantize(x, fq.QCfg(elem), -1)


class KVHook:
    """Emulates a tiered / evicting KV cache for one attention layer."""

    def __init__(self, tiers, rotate, keep_ratio=1.0, window=16, score="cum"):
        self.tiers = tiers            # list of (max_age_exclusive or None, elem)
        self.rotate = rotate
        self.keep_ratio = keep_ratio
        self.window = window
        self.score = score            # "cum": accumulated mass (H2O-style); "mean": per query seen
        self.bits_num = 0.0
        self.bits_den = 0.0

    def __call__(self, q, k, v):
        B, H, T, hd = q.shape
        scale = 1 / math.sqrt(hd)
        dev = q.device
        qi = torch.arange(T, device=dev).view(T, 1)
        kj = torch.arange(T, device=dev).view(1, T)
        age = qi - kj                                      # >= 0 is visible
        causal = age >= 0
        qr = fq.rotate(q, -1) if self.rotate else q

        # tier of every (query, key) pair by age
        tier_masks, lo = [], 0
        for hi, _ in self.tiers:
            hi_v = T + 1 if hi is None else hi
            tier_masks.append(causal & (age >= lo) & (age < hi_v))
            lo = hi_v

        # eviction: keep the recent window + top keys by accumulated attention
        keep = causal.clone()
        if self.keep_ratio < 1.0:
            p_full = torch.softmax((q @ k.transpose(-1, -2) * scale).masked_fill(~causal, -1e30), -1)
            acc = torch.cumsum(p_full, dim=2) - p_full     # attention received from earlier queries
            if self.score == "mean":                       # normalise by how many queries saw the key
                acc = acc / age.clamp(min=1).float()
            budget = (self.keep_ratio * (qi + 1).float()).ceil().long().clamp(min=1)
            old = causal & (age >= self.window)
            n_old_keep = (budget - self.window).clamp(min=0)              # (T,1)
            score = acc.masked_fill(~old, -1.0)
            rank = score.argsort(dim=-1, descending=True).argsort(dim=-1)
            keep_old = old & (rank < n_old_keep.view(1, 1, T, 1))
            keep = (causal & (age < self.window)) | keep_old

        scores = torch.zeros(B, H, T, T, device=dev)
        vt = []
        for (hi, elem), m in zip(self.tiers, tier_masks):
            kc = compress(k, elem, self.rotate)
            vc = compress(v, elem, self.rotate)
            scores = scores + (qr @ kc.transpose(-1, -2)) * m
            vt.append((vc, m))
        scores = (scores * scale).masked_fill(~keep, -1e30)
        p = torch.softmax(scores, -1)
        out = sum((p * m) @ vc for vc, m in vt)
        if self.rotate:
            out = fq.rotate(out, -1)      # H/4 is symmetric and orthogonal: its own inverse

        # stored bits per cached element, averaged over all (query, key) pairs
        kept = keep.expand(B, H, T, T).float()
        for (hi, elem), m in zip(self.tiers, tier_masks):
            self.bits_num += float((kept * m).sum()) * BITS[elem]
        self.bits_den += float(causal.sum()) * B * H
        return out


@torch.no_grad()
def eval_cfg(model, data, cfg, nbatch=24, bs=16):
    hooks = []
    for blk in model.blocks:
        h = KVHook(**cfg) if cfg else None
        blk.attn_hook = h
        hooks.append(h)
    gen = torch.Generator().manual_seed(11)
    it = batches(data, CTX, bs, gen, device=next(model.parameters()).device)
    tot = 0.0
    for _ in range(nbatch):
        x, y = next(it)
        tot += F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
    bits = 16.0
    if cfg:
        bits = sum(h.bits_num for h in hooks) / sum(h.bits_den for h in hooks)
    for blk in model.blocks:
        blk.attn_hook = None
    return tot / nbatch, bits


T842 = [(16, "int8"), (64, "int4"), (None, "int2s")]
CONFIGS = [
    ("BF16 cache (reference)", None),
    ("INT8 everywhere", dict(tiers=[(None, "int8")], rotate=False)),
    ("INT4, no rotation", dict(tiers=[(None, "int4")], rotate=False)),
    ("INT4 + Hadamard", dict(tiers=[(None, "int4")], rotate=True)),
    ("INT2S, no rotation", dict(tiers=[(None, "int2s")], rotate=False)),
    ("INT2S + Hadamard", dict(tiers=[(None, "int2s")], rotate=True)),
    ("Tiered 8/4/2", dict(tiers=T842, rotate=False)),
    ("Tiered 8/4/2 + Hadamard", dict(tiers=T842, rotate=True)),
    ("Tiered 8/4", dict(tiers=[(16, "int8"), (None, "int4")], rotate=False)),
    ("Eviction only, keep 75% (accumulated score)", dict(tiers=[(None, "bf16")], rotate=False, keep_ratio=0.75)),
    ("Eviction only, keep 75% (mean score)", dict(tiers=[(None, "bf16")], rotate=False, keep_ratio=0.75,
                                                  score="mean")),
    ("Eviction only, keep 50% (accumulated score)", dict(tiers=[(None, "bf16")], rotate=False, keep_ratio=0.5)),
    ("Eviction only, keep 50% (mean score)", dict(tiers=[(None, "bf16")], rotate=False, keep_ratio=0.5,
                                                  score="mean")),
    ("Tiered 8/4/2 + keep 75% (mean score)", dict(tiers=T842, rotate=False, keep_ratio=0.75, score="mean")),
    ("Tiered 8/4/2 + keep 50% (mean score)", dict(tiers=T842, rotate=False, keep_ratio=0.5, score="mean")),
]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    args = ap.parse_args()
    device = pick_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    ck = os.path.join(RESULTS, "charlm_fp32.pt")
    if not os.path.exists(ck):
        sys.exit("run train_charlm.py --recipes fp32 first")
    model, mcfg = load_checkpoint(ck, device)
    assert mcfg["ctx"] >= CTX, "the KV study evaluates at a %d-token context" % CTX
    data = load_corpus()
    data_va = data[int(0.95 * len(data)):]

    rows = []
    base = None
    for name, cfg in CONFIGS:
        loss, bits = eval_cfg(model, data_va, cfg)
        if base is None:
            base = loss
        rows.append(dict(name=name, loss=loss, bits=bits, delta=100 * (loss / base - 1)))
        print("%-36s loss %.4f (%+.2f%%)  %.2f bits/elem  (%.1fx smaller than BF16)"
              % (name, loss, rows[-1]["delta"], bits, 16 / bits), flush=True)

    lines = ["# Reasoning compression: KV-cache experiment",
             "",
             "Model: FP32 byte-level transformer from `train_charlm.py` (%d layers, d=%d, head_dim %d,"
             % (mcfg["nl"], mcfg["d"], mcfg["d"] // mcfg["nh"]),
             "context %d). The KV cache is emulated per (query, key) pair: a key/value's storage"
             % CTX,
             "format depends on its age, as the S1 Reasoning Compression Engine stores it.",
             "Tier boundaries at this context: newest 16 tokens INT8, ages 16-63 INT4, older INT2S.",
             "Bits/elem = stored bits per cached K/V element including the UE5M3 scale byte",
             "(0.5 bit/elem), averaged over all (query, key) pairs and counting evicted tokens as 0.",
             "",
             "| Cache format | Val loss (nats/byte) | vs BF16 | Bits / elem | Compression vs BF16 |",
             "|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append("| %s | %.4f | %+.2f%% | %.2f | %.1fx |" % (r["name"], r["loss"], r["delta"], r["bits"],
                                                              16 / r["bits"]))
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "kv_compress.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    json.dump(rows, open(os.path.join(RESULTS, "kv_compress.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

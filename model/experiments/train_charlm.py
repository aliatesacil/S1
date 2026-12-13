"""Train a small byte-level transformer with S1 arithmetic vs FP32.

Every linear layer runs its forward, dgrad and wgrad GEMMs through the S1
number system (model/s1/fakequant.py).  Recipes compared:

  fp32      reference
  s1        S1 default: INT4 + UE5M3/16, Hadamard on all GEMMs, stochastic
            rounding of gradients, random-sign Hadamard on wgrad, BF16 master
            weights with stochastic rounding, LM head in block INT8
  s1_fp4    same with FP4 (E2M1) elements
  s1_nosr   S1 without stochastic rounding
  s1_norot  S1 without the Hadamard rotation
  mxfp4     naive baseline: FP4, power-of-two scale per 32, nearest rounding,
            no rotation, FP32 master

Usage: python model/experiments/train_charlm.py [--steps N] [--recipes a,b]
                                                 [--device auto|cpu|cuda] [--d 128 --layers 4 --heads 4]
Writes results/train_charlm.md and results/train_charlm.json (or under $S1_RESULTS).
On a GPU, colab/train_on_colab.sh runs this on a Google Colab VM.
"""

import argparse
import json
import math
import os
import time

import torch

from common import GPT, RESULTS, AdamW, batches, evaluate, load_corpus, pick_device, save_checkpoint


def run(recipe, data_tr, data_va, steps, cfg, bs, lr, seed, log_every, device, progress_every=0):
    ctx = cfg["ctx"]
    torch.manual_seed(seed)
    model = GPT(d=cfg["d"], nl=cfg["nl"], nh=cfg["nh"], ctx=ctx, recipe_name=recipe).to(device)
    master = "fp32" if recipe in ("fp32", "mxfp4", "s1_fp32m") else "bf16_sr"
    opt = AdamW(model.parameters(), lr=lr, master=master)
    gen = torch.Generator().manual_seed(seed)
    it = batches(data_tr, ctx, bs, gen, device=device)
    curve = []
    t0 = time.time()
    for step in range(1, steps + 1):
        warm = min(1.0, step / 100)
        cos = 0.5 * (1 + math.cos(math.pi * step / steps))
        x, y = next(it)
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            curve.append((step, float("nan")))
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(lr * warm * (0.1 + 0.9 * cos))
        if step % log_every == 0 or step == steps:
            va = evaluate(model, data_va, ctx)
            curve.append((step, va))
            print("  %-9s step %5d  train %.4f  val %.4f  (%.0fs)" % (recipe, step, loss.item(), va,
                                                                     time.time() - t0), flush=True)
        elif progress_every and step % progress_every == 0:
            print("  %-9s step %5d  train %.4f  (%.0fs)" % (recipe, step, loss.item(), time.time() - t0),
                  flush=True)
    if recipe == "fp32" and seed == 0:
        os.makedirs(RESULTS, exist_ok=True)
        save_checkpoint(model, cfg, os.path.join(RESULTS, "charlm_fp32.pt"))
    return curve, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--recipes", default="fp32,s1,s1_fp4,s1_nosr,s1_norot,mxfp4")
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--d", type=int, default=128, help="model width")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--progress", type=int, default=0, help="print a progress line every N steps")
    ap.add_argument("--report", action="store_true", help="only rebuild the table")
    ap.add_argument("--tag", default="", help="suffix for the result name (e.g. a second seed)")
    args = ap.parse_args()
    if args.report:
        report(os.path.join(RESULTS, "train_charlm"))
        return
    if args.threads:
        torch.set_num_threads(args.threads)

    device = pick_device(args.device)
    cfg = dict(d=args.d, nl=args.layers, nh=args.heads, ctx=args.ctx)
    data = load_corpus()
    n = int(0.95 * len(data))
    data_tr, data_va = data[:n], data[n:]
    print("corpus: %d bytes (train %d / val %d)" % (len(data), n, len(data) - n))
    print("device: %s%s  model: %s" % (device, " (%s)" % torch.cuda.get_device_name(0)
                                       if device.type == "cuda" else "", cfg), flush=True)

    rdir = os.path.join(RESULTS, "train_charlm")
    os.makedirs(rdir, exist_ok=True)
    for r in args.recipes.split(","):
        if not r:
            continue
        curve, secs = run(r, data_tr, data_va, args.steps, cfg, args.bs, args.lr, args.seed,
                          log_every=max(1, args.steps // 5), device=device, progress_every=args.progress)
        json.dump({"curve": curve, "final_val": curve[-1][1], "seconds": secs, "steps": args.steps,
                   "ctx": args.ctx, "bs": args.bs, "model": cfg, "device": str(device),
                   "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None},
                  open(os.path.join(rdir, r + args.tag + ".json"), "w"), indent=1)
    report(rdir)


def report(rdir):
    results = {}
    for f in sorted(os.listdir(rdir)):
        if f.endswith(".json"):
            results[f[:-5]] = json.load(open(os.path.join(rdir, f)))
    if not results:
        return
    any_r = next(iter(results.values()))
    m = any_r.get("model", {"nl": 4, "d": 128, "nh": 4})

    base = results.get("fp32", {}).get("final_val")
    lines = ["# Training with S1 arithmetic: byte-level transformer",
             "",
             "%d-layer, d=%d, %d heads, context %d, batch %d, %d steps, AdamW, same seed and data order%s."
             % (m["nl"], m["d"], m["nh"], any_r["ctx"], any_r["bs"], any_r["steps"],
                "; trained on %s" % any_r["gpu"] if any_r.get("gpu") else ""),
             "Corpus: Python standard-library sources (byte level), 95/5 train/val split.",
             "Validation loss in nats per byte (lower is better). Every linear layer runs fwd, dgrad and",
             "wgrad GEMMs in the listed number format; attention softmax/score math stays in floating",
             "point (it runs on the S1 vector unit).",
             "",
             "",
             "Recipes: `fp32` reference; `s1` = S1 default (INT4 + H16 + UE5M3/16 in all three GEMMs,",
             "stochastic rounding of gradients, random-sign H16 on wgrad, BF16 master weights with",
             "stochastic rounding, LM head in block INT8); `s1_fp4` = same with FP4 elements; `s1_nosr` =",
             "no stochastic rounding; `s1_norot` = no Hadamard rotation; `s1_fp32m` = S1 GEMMs with FP32",
             "master weights (isolates the BF16-master cost); `mxfp4` = naive OCP-MX-style FP4 (power-of-two",
             "scale per 32, nearest rounding, no rotation, FP32 master); `fp32_seed1` = FP32 with another",
             "seed (run-to-run noise).",
             "",
             "| Recipe | Final val loss | vs FP32 | Bits per byte |",
             "|---|---:|---:|---:|"]
    order = ["fp32", "fp32_seed1", "s1", "s1_fp32m", "s1_fp4", "s1_nosr", "s1_norot", "mxfp4"]
    for r in order + [k for k in results if k not in order]:
        if r not in results:
            continue
        v = results[r]["final_val"]
        rel = "-" if base is None or r == "fp32" else "%+.1f%%" % (100 * (v / base - 1))
        lines.append("| %s | %.4f | %s | %.3f |" % (r, v, rel, v / math.log(2)))
    with open(os.path.join(RESULTS, "train_charlm.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(RESULTS, "train_charlm.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

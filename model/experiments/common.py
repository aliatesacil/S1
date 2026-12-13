"""Shared pieces for the S1 experiments: data, a small GPT, S1 arithmetic hooks."""

from __future__ import annotations

import glob
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "model"))
from s1 import fakequant as fq  # noqa: E402

# S1_RESULTS redirects all outputs (used by the Colab runner to keep GPU runs separate)
RESULTS = os.environ.get("S1_RESULTS") or os.path.join(ROOT, "results")


def corpus_bytes(max_bytes: int = 6_000_000) -> bytes:
    """Byte-level corpus: the Python standard library sources on this machine.

    Deterministic (sorted file list), offline, and code has real long-range
    structure (indentation, names, brackets) for the attention experiments.
    If S1_CORPUS names a file, that file is used instead, so runs on another
    machine (e.g. a Colab VM with a different Python) see the same data.
    """
    path = os.environ.get("S1_CORPUS")
    if path:
        with open(path, "rb") as fh:
            return fh.read()[:max_bytes]
    import sysconfig
    libdir = sysconfig.get_paths()["stdlib"]
    files = sorted(glob.glob(os.path.join(libdir, "*.py")))
    buf = bytearray()
    for f in files:
        with open(f, "rb") as fh:
            buf += fh.read() + b"\n"
        if len(buf) >= max_bytes:
            break
    return bytes(buf[:max_bytes])


def load_corpus(max_bytes: int = 6_000_000) -> torch.Tensor:
    return torch.frombuffer(bytearray(corpus_bytes(max_bytes)), dtype=torch.uint8).long()


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def batches(data: torch.Tensor, ctx: int, bs: int, gen: torch.Generator, device=None):
    while True:
        ix = torch.randint(0, len(data) - ctx - 1, (bs,), generator=gen)
        x = torch.stack([data[i:i + ctx] for i in ix])
        y = torch.stack([data[i + 1:i + ctx + 1] for i in ix])
        if device is not None:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        yield x, y


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class S1Linear(nn.Module):
    """Linear layer whose fwd / dgrad / wgrad GEMMs use an S1 recipe."""

    def __init__(self, din, dout, recipe: fq.Recipe):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dout, din) * (1 / math.sqrt(din)))
        self.recipe = recipe

    def forward(self, x):
        return fq.s1_linear(x, self.weight, self.recipe)


class Block(nn.Module):
    def __init__(self, d, nh, recipe):
        super().__init__()
        self.nh = nh
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = S1Linear(d, 3 * d, recipe)
        self.proj = S1Linear(d, d, recipe)
        self.fc1 = S1Linear(d, 4 * d, recipe)
        self.fc2 = S1Linear(4 * d, d, recipe)
        self.attn_hook = None      # set by kv_compress.py to emulate a compressed KV cache

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=-1)
        q, k, v = (t.view(B, T, self.nh, D // self.nh).transpose(1, 2) for t in (q, k, v))
        if self.attn_hook is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            a = self.attn_hook(q, k, v)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, d=128, nl=4, nh=4, ctx=256, recipe_name="fp32"):
        super().__init__()
        r = fq.recipe(recipe_name)
        # the LM head runs as block-INT8 on S1 (nibble-sliced through the same array)
        head_r = r if recipe_name == "fp32" else fq.Recipe(
            fq.QCfg("int8"), fq.QCfg("int8"), fq.QCfg("int8", stochastic=True), fq.QCfg("int8"),
            fq.QCfg("int8", stochastic=True), fq.QCfg("int8"))
        self.tok = nn.Embedding(256, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, nh, r) for _ in range(nl)])
        self.lnf = nn.LayerNorm(d)
        self.head = S1Linear(d, 256, head_r)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))


class AdamW:
    """Minimal AdamW.  master='bf16_sr' keeps weights in BF16 with stochastic
    rounding after each update and the moments in BF16, as S1 stores them."""

    def __init__(self, params, lr, wd=0.1, betas=(0.9, 0.95), eps=1e-8, master="fp32"):
        self.p = [p for p in params if p.requires_grad]
        self.lr, self.wd, self.b1, self.b2, self.eps = lr, wd, betas[0], betas[1], eps
        self.m = [torch.zeros_like(p) for p in self.p]
        self.v = [torch.zeros_like(p) for p in self.p]
        self.t = 0
        self.master = master
        if master == "bf16_sr":
            for p in self.p:
                p.data = fq.bf16_round(p.data, stochastic=False)

    @torch.no_grad()
    def step(self, lr):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, m, v in zip(self.p, self.m, self.v):
            g = p.grad
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            upd = (m / c1) / ((v / c2).sqrt() + self.eps)
            decay = self.wd if p.dim() >= 2 else 0.0
            newp = p - lr * (upd + decay * p)
            if self.master == "bf16_sr":
                p.copy_(fq.bf16_round(newp, stochastic=True))
                m.copy_(fq.bf16_round(m, stochastic=False))
                v.copy_(fq.bf16_round(v, stochastic=False))
            else:
                p.copy_(newp)
            p.grad = None


DEFAULT_CFG = dict(d=128, nl=4, nh=4, ctx=256)


def save_checkpoint(model: "GPT", cfg: dict, path: str):
    """Save weights (path) and the model shape (path with .json) for later studies."""
    import json
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)
    with open(os.path.splitext(path)[0] + ".json", "w") as f:
        json.dump(cfg, f)


def load_checkpoint(path: str, device="cpu") -> tuple["GPT", dict]:
    """Load an FP32 checkpoint written by save_checkpoint (or an older bare state dict)."""
    import json
    cfg = dict(DEFAULT_CFG)
    meta = os.path.splitext(path)[0] + ".json"
    if os.path.exists(meta):
        cfg.update(json.load(open(meta)))
    model = GPT(d=cfg["d"], nl=cfg["nl"], nh=cfg["nh"], ctx=cfg["ctx"])
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(device).eval(), cfg


@torch.no_grad()
def evaluate(model, data, ctx, nbatch=24, bs=32, seed=7):
    gen = torch.Generator().manual_seed(seed)
    it = batches(data, ctx, bs, gen, device=next(model.parameters()).device)
    model.eval()
    tot = 0.0
    for _ in range(nbatch):
        x, y = next(it)
        tot += F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
    model.train()
    return tot / nbatch

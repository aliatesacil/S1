"""Compare compressed number formats: SNR of quantising real and synthetic tensors.

Rows are formats (element type, block size, scale type, rotation); columns
are tensor populations.  Synthetic populations probe the shapes found in
networks; the "model" populations are the actual weights and activations of
the trained byte-level transformer (if results/charlm_fp32.pt exists).

Writes results/formats_snr.md
"""

import os

import torch

from common import GPT, RESULTS, batches, load_corpus
from s1 import fakequant as fq

torch.manual_seed(0)

FORMATS = [
    # label, QCfg, rotate, stored bits/element
    ("MXFP4 (OCP: FP4, /32, E8M0)", fq.QCfg("fp4", block=32, scale="e8m0_ocp"), False, 4 + 8 / 32),
    ("NVFP4-like (FP4, /16, E4M3)", fq.QCfg("fp4", scale="e4m3"), False, 4 + 8 / 16),
    ("S1 FP4 (/16, UE5M3)", fq.QCfg("fp4"), False, 4.5),
    ("S1 FP4 + H16", fq.QCfg("fp4"), True, 4.5),
    ("S1 INT4 (/16, UE5M3)", fq.QCfg("int4"), False, 4.5),
    ("**S1 INT4 + H16 (default)**", fq.QCfg("int4"), True, 4.5),
    ("INT4 /16 pow2 scale + H16", fq.QCfg("int4", scale="e8m0"), True, 4.5),
    ("S1 INT2S + H16 (KV, oldest tier)", fq.QCfg("int2s"), True, 2.5),
    ("S1 INT8 (/16, UE5M3)", fq.QCfg("int8"), False, 8.5),
]


def synthetic(n=1 << 20):
    a = torch.randn(n // 1024, 1024)
    a[:, torch.randperm(1024)[:20]] *= 20          # a few outlier channels
    return {
        "Gaussian": torch.randn(n),
        "Laplace": torch.distributions.Laplace(0.0, 1.0).sample((n,)),
        "Student-t (3)": torch.distributions.StudentT(3.0).sample((n,)),
        "Outlier channels": a,
    }


def model_tensors():
    ck = os.path.join(RESULTS, "charlm_fp32.pt")
    if not os.path.exists(ck):
        return {}
    model = GPT()
    model.load_state_dict(torch.load(ck))
    model.eval()
    w = [m.weight.detach() for m in model.modules() if hasattr(m, "recipe")]   # blocks along in_features
    acts, grads = [], []
    hooks = [m.register_forward_hook(lambda mod, i, o: acts.append(i[0].detach().reshape(-1, i[0].shape[-1])))
             for m in model.modules() if hasattr(m, "recipe")]
    data = load_corpus()
    x, y = next(batches(data, 256, 8, torch.Generator().manual_seed(3)))
    out = model(x)
    for h in hooks:
        h.remove()
    # output gradients of each linear layer (what the backward GEMMs compress)
    gh = [m.register_full_backward_hook(lambda mod, gi, go: grads.append(go[0].detach().reshape(-1, go[0].shape[-1])))
          for m in model.modules() if hasattr(m, "recipe")]
    model.train()
    out = model(x)
    torch.nn.functional.cross_entropy(out.flatten(0, 1), y.flatten()).backward()
    for h in gh:
        h.remove()
    return {
        "Model weights": w,
        "Model activations": acts,
        "Model gradients": grads,
    }


def snr(x, cfg, rot):
    """SNR in dB of x after compression (blocks along the last dim)."""
    if isinstance(x, list):          # several tensors: pool the error energy
        num = den = 0.0
        for t in x:
            t = t[..., : (t.shape[-1] // 16) * 16]
            if t.shape[-1] == 0:
                continue
            y = fq.quantize(fq.rotate(t, -1) if rot else t, cfg)
            y = fq.rotate(y, -1) if rot else y
            num += float((t ** 2).sum())
            den += float(((t - y) ** 2).sum())
        return 10 * torch.log10(torch.tensor(num / den)).item()
    x = x.reshape(-1, 1024) if x.numel() % 1024 == 0 else x.reshape(-1, 16)
    y = fq.quantize(fq.rotate(x, -1) if rot else x, cfg)
    y = fq.rotate(y, -1) if rot else y
    return fq.snr_db(x, y)


def main():
    pops = {**synthetic(), **model_tensors()}
    names = list(pops)
    lines = ["# Number-format study: signal-to-noise ratio (dB, higher is better)",
             "",
             "Each tensor is compressed and decompressed; SNR = 10 log10(signal / error energy).",
             "Blocks run along the last dimension (the GEMM reduction dimension). +H16 = 16-point",
             "Walsh-Hadamard rotation before compression, as the S1 compressor applies it.",
             "Every 6 dB is one bit of effective precision.",
             "",
             "| Format | bits/elem | " + " | ".join(names) + " |",
             "|---|---:|" + "---:|" * len(names)]
    for label, cfg, rot, bits in FORMATS:
        vals = [snr(pops[n], cfg, rot) for n in names]
        lines.append("| %s | %.2f | " % (label, bits) + " | ".join("%.2f" % v for v in vals) + " |")
        print(lines[-1], flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "formats_snr.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

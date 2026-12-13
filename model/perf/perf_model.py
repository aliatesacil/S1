"""S1 SoC performance, memory, area and power model -> results/perf.md

Everything here is an analytical estimate.  Inputs are (a) the S1
configuration below, (b) the measured gate counts in synth/area.json, and
(c) the technology and energy assumptions in TECH, which are stated
explicitly so they can be replaced with foundry/IP numbers.
"""

import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, "results")

# ----------------------------------------------------------------------------
# S1 configuration
# ----------------------------------------------------------------------------
S1 = dict(
    clusters=4,
    tile_rows=16, tile_cols=16,          # BDU16 array per cluster
    lanes=16,                            # MACs per BDU16
    f_hz=1.0e9,
    rcu_blocks_per_cycle=4,              # compressor throughput per cluster (16 elem/block)
    vu_fp32_lanes=32,                    # vector unit FMA lanes per cluster
    sram_cluster_mb=1.0,
    sram_l2_mb=4.0,
    dram_gbs=34.1,                       # LPDDR4X-4266, 64-bit
    dram_eff=0.80,
    dram_gb=16,
    pcie_gbs=3.94,                       # Gen3 x4
)

# ----------------------------------------------------------------------------
# Technology / energy assumptions (22 nm class, 0.8 V).  Replace with real data.
# ----------------------------------------------------------------------------
TECH = dict(
    mge_per_mm2=1.5,         # routed logic density, million NAND2-eq per mm^2
    sizing=1.25,             # timing-driven sizing / buffering over unit-gate counts
    sram_mbit_per_mm2=5.0,   # high-density SRAM macros incl. periphery
    lpddr_phy_mm2=5.0,       # x64 LPDDR4X PHY + controller
    pcie_mm2=2.0,            # Gen3 x4 PHY + controller
    usb_mm2=0.6,
    cpu_mm2=1.5,             # RV64GC application core + 4 RV32 sequencers + caches
    io_ring_mm2=3.0,
    vu_ge_per_lane=18e3,     # FP32 FMA lane incl. register file slice
    noc_dma_mge=2.0,
    e_mac_pj=0.12,           # 4-bit MAC incl. adder tree, scale, accumulate (from ~785 GE/MAC)
    e_sram_pj_bit=0.20,
    e_dram_pj_bit=5.0,       # LPDDR4X incl. PHY
    e_vu_flop_pj=1.0,
    p_static_w=0.6,
    p_ctrl_w=0.7,            # CPU complex, NoC, PCIe idle
    wafer_usd=3500.0,        # 300 mm, 22 nm class (planning assumption)
    d0_per_cm2=0.10,         # defect density for the yield model
)

ELEM_BITS = {"s1q4": 4.5, "int8": 8.5, "bf16": 16.0, "int2s": 2.5}


def peak_macs():
    return S1["clusters"] * S1["tile_rows"] * S1["tile_cols"] * S1["lanes"]


def peak_tops(passes=1):
    """Dense TOPS (2 ops per MAC).  passes = nibble passes (INT8xINT8 = 4)."""
    return 2 * peak_macs() * S1["f_hz"] / passes / 1e12


# ----------------------------------------------------------------------------
# Area
# ----------------------------------------------------------------------------
def area():
    with open(os.path.join(ROOT, "synth", "area.json")) as f:
        a = json.load(f)
    blk = {k: v["ge"] for k, v in a["blocks"].items()}
    t = TECH
    tiles_ge = S1["clusters"] * a["tile16_ge"]
    rcu_ge = S1["clusters"] * S1["rcu_blocks_per_cycle"] * (blk["fwht"] + blk["quant"] + blk["rng"])
    psum_ge = S1["clusters"] * S1["tile_rows"] * blk["xacc"]
    vu_ge = S1["clusters"] * S1["vu_fp32_lanes"] * t["vu_ge_per_lane"]
    noc_ge = t["noc_dma_mge"] * 1e6
    logic_mge = (tiles_ge + rcu_ge + psum_ge + vu_ge + noc_ge) / 1e6
    logic_mm2 = logic_mge * t["sizing"] / t["mge_per_mm2"]
    sram_mbit = 8 * (S1["clusters"] * S1["sram_cluster_mb"] + S1["sram_l2_mb"])
    sram_mm2 = sram_mbit / t["sram_mbit_per_mm2"]
    fixed = t["lpddr_phy_mm2"] + t["pcie_mm2"] + t["usb_mm2"] + t["cpu_mm2"] + t["io_ring_mm2"]
    total = logic_mm2 + sram_mm2 + fixed
    parts = [
        ("Tensor tiles (4 x 16x16 BDU16)", tiles_ge / 1e6 * t["sizing"] / t["mge_per_mm2"]),
        ("Rotate-and-compress units (16 x FWHT16+QUANT16+RNG)", rcu_ge / 1e6 * t["sizing"] / t["mge_per_mm2"]),
        ("Partial-sum XACCs", psum_ge / 1e6 * t["sizing"] / t["mge_per_mm2"]),
        ("Vector units (4 x 32 FP32 lanes)", vu_ge / 1e6 * t["sizing"] / t["mge_per_mm2"]),
        ("NoC, DMA, RCE control", noc_ge / 1e6 * t["sizing"] / t["mge_per_mm2"]),
        ("SRAM (%.0f MB)" % (sram_mbit / 8), sram_mm2),
        ("LPDDR4X x64 PHY + controller", t["lpddr_phy_mm2"]),
        ("PCIe Gen3 x4 + USB 3", t["pcie_mm2"] + t["usb_mm2"]),
        ("RISC-V CPU complex", t["cpu_mm2"]),
        ("I/O ring, pads", t["io_ring_mm2"]),
    ]
    return dict(parts=parts, total=total, logic_mge=logic_mge, sram_mbit=sram_mbit)


def die_cost(area_mm2):
    t = TECH
    r = 150.0
    gross = math.pi * r * r / area_mm2 - math.pi * 2 * r / math.sqrt(2 * area_mm2)
    yld = math.exp(-area_mm2 / 100 * t["d0_per_cm2"])
    good = gross * yld
    return dict(gross=gross, yield_=yld, good=good, usd=t["wafer_usd"] / good)


# ----------------------------------------------------------------------------
# Workloads
# ----------------------------------------------------------------------------
# Llama-3-style GQA configurations (layers, d_model, kv_heads, head_dim, d_ff, vocab, tied)
MODELS = {
    "1B": dict(L=16, d=2048, nh=32, kvh=8, hd=64, ff=8192, vocab=128256, tied=True),
    "3B": dict(L=28, d=3072, nh=24, kvh=8, hd=128, ff=8192, vocab=128256, tied=True),
    "8B": dict(L=32, d=4096, nh=32, kvh=8, hd=128, ff=14336, vocab=128256, tied=False),
}
INT8_PASSES = 4          # INT8 x INT8 GEMMs run as 4 nibble passes through the 4-bit array


def attn_ops_per_token(m, ctx_avg):
    """QK^T + PV multiply-adds (x2 ops) for one token attending to ctx_avg keys."""
    return 2 * 2 * m["L"] * m["nh"] * m["hd"] * ctx_avg


def params(m):
    attn = m["d"] * m["d"] * 2 + m["d"] * m["kvh"] * m["hd"] * 2
    mlp = 3 * m["d"] * m["ff"]
    body = m["L"] * (attn + mlp)
    emb = m["vocab"] * m["d"] * (1 if m["tied"] else 2)
    return body, emb


def kv_elems_per_token(m):
    return m["L"] * 2 * m["kvh"] * m["hd"]


def tiered_bits(ctx, w8=128, w4=1024, keep=1.0):
    """Average stored bits per KV element over a context of ctx tokens."""
    n8 = min(ctx, w8)
    n4 = min(max(ctx - w8, 0), w4 - w8)
    n2 = max(ctx - w4, 0) * keep
    return (n8 * ELEM_BITS["int8"] + n4 * ELEM_BITS["s1q4"] + n2 * ELEM_BITS["int2s"]) / ctx


KV_MODES = {
    "BF16": lambda ctx: 16.0,
    "S1Q4": lambda ctx: ELEM_BITS["s1q4"],
    "Tiered 8/4/2": lambda ctx: tiered_bits(ctx),
    "Tiered + keep 75%": lambda ctx: tiered_bits(ctx, keep=0.75),
}


def decode(mname, ctx, kv_mode, batch=1):
    m = MODELS[mname]
    body, emb = params(m)
    w_bytes = body * ELEM_BITS["s1q4"] / 8 + emb * ELEM_BITS["int8"] / 8
    if m["tied"]:
        w_read = w_bytes                     # the tied matrix is read once for the head
    else:
        w_read = body * ELEM_BITS["s1q4"] / 8 + m["vocab"] * m["d"] * ELEM_BITS["int8"] / 8
    kv_bytes = kv_elems_per_token(m) * ctx * KV_MODES[kv_mode](ctx) / 8
    bytes_per_step = w_read + batch * kv_bytes
    t_mem = bytes_per_step / (S1["dram_gbs"] * 1e9 * S1["dram_eff"])
    ops = batch * (2 * body + 2 * m["vocab"] * m["d"] * 2 + attn_ops_per_token(m, ctx) * INT8_PASSES)
    t_cmp = ops / (peak_tops() * 1e12 * 0.5)
    t = max(t_mem, t_cmp)
    fits = (w_bytes + batch * kv_bytes) / 1e9 <= S1["dram_gb"] * 0.9
    return dict(tok_s=batch / t, w_gb=w_bytes / 1e9, kv_gb=batch * kv_bytes / 1e9,
                bound="memory" if t_mem >= t_cmp else "compute", fits=fits)


def prefill(mname, ctx, util=0.55):
    """Prompt tokens/s.  Linear layers in S1Q4; attention GEMMs in INT8 (4 passes);
    logits only for the last prompt token (negligible)."""
    m = MODELS[mname]
    body, emb = params(m)
    ops = 2 * body + attn_ops_per_token(m, ctx / 2) * INT8_PASSES
    return peak_tops() * 1e12 * util / ops


# training configurations: (layers, d, heads, ctx, vocab)
TRAIN = {
    "125M": dict(L=12, d=768, ctx=1024, vocab=50304),
    "350M": dict(L=24, d=1024, ctx=1024, vocab=50304),
    "1.3B": dict(L=24, d=2048, ctx=2048, vocab=50304),
}


def train(name, util=0.40, chips=1):
    c = TRAIN[name]
    n_body = 12 * c["L"] * c["d"] ** 2
    n_emb = c["vocab"] * c["d"]
    lin_ops = 6 * n_body                             # 4-bit, full rate
    head_ops = 6 * n_emb * INT8_PASSES               # INT8 head
    # attention GEMMs (QK^T, PV; fwd + 2x bwd; causal -> ctx/2 keys on average) at INT8
    attn_ops = 3 * 2 * 2 * c["L"] * c["d"] * (c["ctx"] / 2) * INT8_PASSES
    eff_ops = lin_ops + head_ops + attn_ops
    tok_s = chips * peak_tops() * 1e12 * util / eff_ops
    n = n_body + n_emb
    # memory: BF16 master + BF16 m + BF16 v + transient BF16 grads for one layer
    state_gb = n * 6 / 1e9
    tokens_chinchilla = 20 * n
    return dict(params=n, tok_s=tok_s, tok_day=tok_s * 86400, state_gb=state_gb,
                days_chinchilla=tokens_chinchilla / (tok_s * 86400))


def lora(mname, util=0.40, rank=16):
    """LoRA fine-tuning on a frozen S1Q4 base: fwd + dgrad through the base (4N ops/token)."""
    m = MODELS[mname]
    body, emb = params(m)
    ops = 4 * body + 4 * m["vocab"] * m["d"] * INT8_PASSES
    tok_s = peak_tops() * 1e12 * util / ops
    mem = (body * ELEM_BITS["s1q4"] + emb * ELEM_BITS["int8"]) / 8 / 1e9
    return dict(tok_s=tok_s, tok_day=tok_s * 86400, base_gb=mem)


def power(mac_util, dram_util, vu_util=0.2):
    t = TECH
    macs = peak_macs() * S1["f_hz"] * mac_util
    p_mac = macs * t["e_mac_pj"] * 1e-12
    # operand fetch: (R+C) blocks x 72 bits per tile-cycle
    bits_per_mac = (S1["tile_rows"] + S1["tile_cols"]) * 72 / (S1["tile_rows"] * S1["tile_cols"] * 16)
    p_sram = macs * bits_per_mac * t["e_sram_pj_bit"] * 1e-12
    p_dram = S1["dram_gbs"] * 1e9 * dram_util * 8 * t["e_dram_pj_bit"] * 1e-12
    p_vu = S1["clusters"] * S1["vu_fp32_lanes"] * 2 * S1["f_hz"] * vu_util * t["e_vu_flop_pj"] * 1e-12
    return p_mac + p_sram + p_dram + p_vu + t["p_static_w"] + t["p_ctrl_w"]


def main():
    L = []
    w = L.append
    w("# S1 performance, area and power model")
    w("")
    w("Generated by `make perf` (model/perf/perf_model.py). Analytical estimates: configuration and")
    w("technology assumptions are listed in the script and below; gate counts come from synth/area.json.")
    w("")
    w("## Peak compute")
    w("")
    w("| Mode | Peak (dense) |")
    w("|---|---:|")
    w("| S1Q4 x S1Q4 (INT4 / FP4 / INT2S) | %.1f TOPS |" % peak_tops(1))
    w("| INT8 x S1Q4 (2 nibble passes) | %.1f TOPS |" % peak_tops(2))
    w("| INT8 x INT8 (4 nibble passes) | %.1f TOPS |" % peak_tops(4))
    w("| FP32 vector unit | %.0f GFLOPS |" % (S1["clusters"] * S1["vu_fp32_lanes"] * 2 * S1["f_hz"] / 1e9))
    w("| Compress throughput (RCU) | %.0f G elements/s |"
      % (S1["clusters"] * S1["rcu_blocks_per_cycle"] * 16 * S1["f_hz"] / 1e9))
    w("| DRAM bandwidth | %.1f GB/s (LPDDR4X-4266 x64), %d GB |" % (S1["dram_gbs"], S1["dram_gb"]))
    w("| Machine balance | %.0f ops/byte |" % (peak_tops() * 1e12 / (S1["dram_gbs"] * 1e9)))
    w("")

    a = area()
    w("## Die area (22 nm class)")
    w("")
    w("Assumptions: %.1f MGE/mm^2 routed logic, x%.2f timing-driven sizing over unit-gate counts, %.1f Mbit/mm^2 SRAM."
      % (TECH["mge_per_mm2"], TECH["sizing"], TECH["sram_mbit_per_mm2"]))
    w("")
    w("| Block | mm^2 |")
    w("|---|---:|")
    for name, mm2 in a["parts"]:
        w("| %s | %.1f |" % (name, mm2))
    w("| **Total** | **%.1f** |" % a["total"])
    dc = die_cost(a["total"])
    w("")
    w("Die cost (planning assumption: $%.0f per 300 mm wafer, D0 = %.2f/cm^2): %.0f gross dies, %.0f%% yield,"
      " **$%.2f per good die** before packaging and test."
      % (TECH["wafer_usd"], TECH["d0_per_cm2"], dc["gross"], 100 * dc["yield_"], dc["usd"]))
    w("")

    w("## Inference: decode (batch 1, weights S1Q4, embeddings/head INT8)")
    w("")
    w("Llama-3-style GQA configurations. Each generated token reads all weights and the whole KV cache;")
    w("tokens/s = effective DRAM bandwidth / bytes per token (all rows are memory-bound).")
    w("")
    w("| Model | Weights | Context | KV format | KV cache | tokens/s |")
    w("|---|---:|---:|---|---:|---:|")
    for mname in MODELS:
        for ctx in (4096, 32768):
            for kv in KV_MODES:
                r = decode(mname, ctx, kv)
                w("| %s | %.2f GB | %dK | %s | %.2f GB | %s |"
                  % (mname, r["w_gb"], ctx // 1024, kv, r["kv_gb"],
                     ("%.1f" % r["tok_s"]) if r["fits"] else "does not fit"))
    w("")
    w("Reasoning-length effect (8B, 32K context): KV cache share of per-token DRAM traffic")
    w("")
    w("| KV format | bits/elem at 32K | KV share of traffic | speed-up vs BF16 KV |")
    w("|---|---:|---:|---:|")
    base = decode("8B", 32768, "BF16")["tok_s"]
    for kv in KV_MODES:
        r = decode("8B", 32768, kv)
        share = r["kv_gb"] / (r["kv_gb"] + decode("8B", 1, kv)["w_gb"])
        w("| %s | %.2f | %.0f%% | %.2fx |" % (kv, KV_MODES[kv](32768), 100 * share, r["tok_s"] / base))
    w("")

    w("Batched decode (parallel reasoning traces / agents), 3B, 8K context per sequence:")
    w("")
    w("| Batch | KV format | KV cache | aggregate tokens/s |")
    w("|---:|---|---:|---:|")
    for b in (1, 4, 16):
        for kv in ("BF16", "Tiered 8/4/2"):
            r = decode("3B", 8192, kv, batch=b)
            w("| %d | %s | %.2f GB | %s |" % (b, kv, r["kv_gb"],
                                              ("%.1f" % r["tok_s"]) if r["fits"] else "does not fit"))
    w("")
    w("## Inference: prefill (compute-bound, 55% utilisation)")
    w("")
    w("| Model | Prompt | prefill tokens/s |")
    w("|---|---:|---:|")
    for mname in MODELS:
        w("| %s | 4K | %.0f |" % (mname, prefill(mname, 4096)))
    w("")

    w("## Training (S1 recipe, 40% utilisation of the 4-bit peak)")
    w("")
    w("Linear-layer GEMMs (fwd, dgrad, wgrad) in S1Q4; LM head and attention GEMMs in INT8 (1/4 rate).")
    w("State: BF16 master weights + BF16 Adam moments (6 bytes/param); activations kept for the")
    w("backward pass are stored compressed (S1Q4).")
    w("")
    w("| Model | Params | tokens/s (1 chip) | tokens/day | optimizer state | days to 20 tokens/param (1 chip / 8 chips) |")
    w("|---|---:|---:|---:|---:|---:|")
    for name in TRAIN:
        r1 = train(name)
        r8 = train(name, chips=8)
        w("| %s | %.0fM | %.0f | %.2fB | %.1f GB | %.1f / %.1f |"
          % (name, r1["params"] / 1e6, r1["tok_s"], r1["tok_day"] / 1e9, r1["state_gb"],
             r1["days_chinchilla"], r8["days_chinchilla"]))
    w("")
    w("| LoRA fine-tune (frozen S1Q4 base) | base in DRAM | tokens/s | tokens/day |")
    w("|---|---:|---:|---:|")
    for mname in MODELS:
        r = lora(mname)
        w("| %s | %.1f GB | %.0f | %.0fM |" % (mname, r["base_gb"], r["tok_s"], r["tok_day"] / 1e6))
    w("")

    w("## Power (estimate)")
    w("")
    w("Energy assumptions: %.2f pJ/MAC (4-bit, incl. tree/scale/accumulate), %.2f pJ/bit SRAM, %.1f pJ/bit DRAM."
      % (TECH["e_mac_pj"], TECH["e_sram_pj_bit"], TECH["e_dram_pj_bit"]))
    w("")
    w("| Scenario | MAC util. | DRAM util. | Power |")
    w("|---|---:|---:|---:|")
    for name, mu, du, vu in (("Idle (clocks gated)", 0.0, 0.0, 0.0), ("Decode, memory-bound", 0.02, 0.8, 0.1),
                             ("Prefill", 0.55, 0.3, 0.2), ("Training", 0.40, 0.5, 0.3),
                             ("Peak (all units)", 1.0, 1.0, 1.0)):
        w("| %s | %.0f%% | %.0f%% | %.1f W |" % (name, 100 * mu, 100 * du, power(mu, du, vu)))
    w("")
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "perf.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

# S1: a low-budget SoC that reasons in compressed numbers

S1 is a system-on-chip design for **training and running neural networks cheaply**. Its central
idea is to keep every number compressed (weights, activations, gradients and the KV cache that
holds a model's chain of thought) and to **compute directly on the compressed form**. Numbers
are expanded only inside the accumulators and the vector unit.

* **Compressed numerical expressions.** Every value is an *S1Q block*: 16 small integers (2, 4
  or 8 bits) sharing one 8-bit scale. All formats decode to the same 5-bit integer, so one tiny
  multiplier type runs every format. Scales are metadata known before compute, so the
  accumulators are cheap fixed-point adders.
* **Compressed reasoning.** Long chains of thought make the KV cache, not the weights, the
  dominant memory cost. S1's Reasoning Compression Engine stores the cache as paged blocks
  whose precision decays with age (INT8 → INT4 → 2-bit). That is 4× smaller than BF16 at
  +0.26 % loss in our test, and ≈6× at 32K-token reasoning lengths.
* **Low budget.** ~41 mm² on a mature 22 nm-class node, LPDDR4X, open-source RISC-V control
  cores, 2.5–4 W typical. It fits an M.2 card.

```
 4 x Q-Cluster  [16x16 BDU16 tensor tile | 4 rotate-and-compress units | 32-lane vector unit | 1 MB]
 + Reasoning Compression Engine + 4 MB L2 + LPDDR4X x64 (34 GB/s) + PCIe Gen3 x4 + RV64 control core
 = 32.8 TOPS (4-bit, dense)  |  8.2 TOPS INT8  |  256 GFLOPS FP32
```

## What is in this repository

| | Status |
|---|---|
| **Architecture specification**: [`docs/architecture.md`](docs/architecture.md) | complete |
| **Number formats**, bit-level: [`docs/number-formats.md`](docs/number-formats.md) | complete |
| **Reasoning compression** (KV-cache engine): [`docs/reasoning-compression.md`](docs/reasoning-compression.md) | complete |
| **Golden model**: bit-exact Python of every datapath block, `model/s1/hw.py` | 20 unit tests pass |
| **RTL**: decode, block dot-product unit, anchored and floating accumulators, FP32 converter, Hadamard rotation, block compressor, RNG, tensor tile, `rtl/` | **bit-exact against the golden model** on 7 testbenches; Verilator-lint clean; 12/12 injected faults caught |
| **Synthesis**: Yosys gate counts and comparison with INT8/BF16 units, `synth/` | done |
| **Experiments**: format study, training with S1 arithmetic, KV-cache compression, `model/experiments/` | done, results in `results/` |
| **Performance / area / power model**: `model/perf/` | done, `results/perf.md` |

## Results

### Measured (RTL synthesis and experiments in this repo)

| Result | Value | Source |
|---|---|---|
| Tensor tile area per MAC, incl. accumulation and FP32 output | **785 GE**, 1.66× smaller than an INT8 MAC with INT32 accumulation (same flow) | `synth/area_report.md` |
| BDU16 core vs simplified BF16 dot unit | 3.0× smaller | `synth/area_report.md` |
| Anchored accumulator vs floating accumulator | 3.5× smaller | `synth/area_report.md` |
| S1 default format (INT4 + Hadamard, /16, UE5M3) vs NVFP4-like / OCP MXFP4 | +0.2–3.5 dB / +1.9–9.2 dB SNR | `results/formats_snr.md` |
| Training a transformer, every linear GEMM (fwd, dgrad, wgrad) in S1 4-bit, BF16 master weights | **+3.9 % val loss vs FP32**; naive MXFP4: +8.0 %; seed noise ±0.4 % | `results/train_charlm.md` |
| KV cache tiered 8/4/2 bits by age | 4.1× smaller than BF16, +0.26 % loss (uniform 2-bit: +13 %) | `results/kv_compress.md` |

### Estimated (analytical model, assumptions stated in `model/perf/perf_model.py`)

| | |
|---|---|
| Peak | 32.8 TOPS 4-bit, 16.4 TOPS INT8×4-bit, 8.2 TOPS INT8 |
| Die | ≈ 41 mm² (22 nm class), ≈ $2.2 per good die before packaging |
| Power | 2.5 W decode · 3.6 W training · 6.7 W all units at peak |
| Decode, batch 1, short context | 32 / 13 / 6 tokens/s for 1B / 3B / 8B |
| 8B model, 32K-token reasoning trace | 3.1 tokens/s (BF16 KV) → **5.3 tokens/s** (tiered KV) |
| 3B model, 16 parallel 8K-token traces | does not fit in 16 GB with BF16 KV → **94 tokens/s aggregate** tiered |
| Pre-training | 125M model to 20 tokens/param in ≈ 3.6 days on one chip |
| LoRA fine-tuning of an 8B model | ≈ 31M tokens/day, base weights in 5 GB |

## Quick start

Requirements: Python 3.10+, numpy, pytest, Icarus Verilog, Verilator, Yosys; PyTorch (CPU) for
the experiments.

```bash
make test          # golden-model unit tests + all RTL testbenches (bit-exact)
make lint          # Verilator -Wall on all RTL
make faults        # fault injection: every injected RTL bug must be caught
make synth         # Yosys gate counts -> synth/area_report.md
make perf          # performance/area/power model -> results/perf.md
make experiments   # format study, training runs, KV-cache study -> results/
make colab-train   # the same training runs, larger, on a Google Colab GPU -> results/colab/
```

`make colab-train` uses the [Google Colab CLI](https://github.com/googlecolab/google-colab-cli);
see [`colab/README.md`](colab/README.md) for the one-time sign-in and settings.

## Layout

```
docs/                    architecture, number formats, reasoning compression
rtl/                     synthesizable Verilog
  s1_decode.v            element decode (any format -> 5-bit integer)
  s1_decode16.v          edge decoder for one block (codes + scale -> q, exponent, mantissa)
  s1_bdu16.v             16-lane block dot-product unit
  s1_aacc.v              anchored fixed-point accumulator (in the tile)
  s1_fx2fp32.v           fixed-point -> FP32, round to nearest even
  s1_xacc.v              floating block accumulator (partial-sum unit)
  s1_fwht16.v            16-point Walsh-Hadamard rotation
  s1_quant16.v           block compressor: scale search, nearest/stochastic rounding
  s1_rng.v               16-lane xorshift32 for stochastic rounding
  s1_tile.v              R x C tensor tile with drain
tb/                      testbenches, vector generator, fault injection
synth/                   Yosys flow, reference INT8/BF16 units, area report
model/s1/hw.py           bit-exact golden model
model/s1/fakequant.py    fast torch emulation of S1 arithmetic (training / inference studies)
model/experiments/       formats_snr.py, train_charlm.py, kv_compress.py
model/perf/perf_model.py SoC performance, area, power, cost model
colab/                   run the training experiments on a Google Colab GPU (Colab CLI)
results/                 generated reports
```

## Design in one page

1. **One integer multiplier for every format.** INT4, FP4 (E2M1), 2-bit and INT8 (as nibble
   passes) all decode to 5-bit signed integers. The format's power of two moves to the
   exponent path.
2. **Block scales with a mantissa.** UE5M3 (unsigned, 5-bit exponent, 3-bit mantissa) per 16
   elements: +2.9–3.0 dB over power-of-two scales for +17 % BDU area.
3. **Rotate, then compress.** A 16-point Hadamard (adders only; 1/4 is an exact shift) spreads
   outliers before 4-bit rounding. With it, INT4 beats FP4.
4. **Scales are metadata, so accumulate in fixed point.** Row and column maximum exponents are
   known before a GEMM tile starts, so every output accumulates in a 48-bit integer anchored
   there: one shifter and one adder, no normalisation.
5. **Training in hardware.** Stochastic rounding (per-lane RNG), random-sign rotation for weight
   gradients, transposed re-compression for the backward pass, BF16 master weights, activations
   saved in 4-bit.
6. **Compress the reasoning memory.** Paged KV cache, precision tiered by age, optional
   attention-mass eviction, copy-on-write forks for parallel reasoning branches.

See [`docs/architecture.md`](docs/architecture.md) §13 for the design decisions and the
alternatives each one was measured against.

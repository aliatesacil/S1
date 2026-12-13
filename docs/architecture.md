# S1 SoC architecture

**S1** is a low-cost system-on-chip for training and running neural networks. It is built
around one idea: **keep every number compressed, and do the reasoning on compressed numbers.**
Weights, activations, gradients, optimizer traffic and the KV cache (the working memory of a
reasoning model) live in 2–8-bit block formats everywhere: in DRAM, in SRAM, on the
interconnect and inside the multiplier array. Decompression happens only at the accumulators
and in the vector unit.

That one decision drives the economics. Compressed operands mean smaller multipliers, so the
die is small and cheap. They also mean fewer bytes per operation, so a cheap LPDDR4X
interface is enough. And a compressed reasoning memory lets long chains of thought fit in an
affordable amount of DRAM.

> Status: the datapath (format decode, block dot-product unit, accumulators, Hadamard
> rotation, block compressor, RNG and a complete tensor tile) is implemented in Verilog and
> verified bit-exact against a Python golden model. The cluster, memory system, RCE and SoC
> integration are specified in this document and modelled analytically in
> `model/perf/perf_model.py`. See §12.

---

## 1. Design goals

| Goal | How S1 meets it |
|---|---|
| Low unit cost | ~41 mm² die on a mature 22 nm-class node, LPDDR4X, no HBM, no advanced packaging |
| Low NRE | open-source RISC-V cores, a single tile design replicated 4×, small number of licensed IP blocks (LPDDR PHY, PCIe PHY) |
| Train, not just infer | stochastic rounding, Hadamard rotation, transposed re-compression, BF16 master weights: the full low-precision training recipe in hardware |
| Run reasoning models | Reasoning Compression Engine: paged KV cache with precision tiering by age (≈6× smaller than BF16 at 32K tokens) and optional eviction |
| Efficiency | 4-bit operands with block scales, 16-element block dot products, anchored fixed-point accumulation |
| Verifiable | every arithmetic block has a bit-exact golden model and a testbench (`make test`) |

## 2. Top level

```
                        +-------------------------------------------------------------+
   PCIe Gen3 x4  <----> |  Host IF / DMA            RISC-V RV64GC control core        |
   USB 3 (dev)   <----> |  (descriptor-aware)       (Linux-capable, open source)      |
                        +------------------------------+------------------------------+
                                                       |
                ==================== on-chip network (512-bit, compressed traffic) ====================
                   |                 |                 |                 |                  |
            +------+------+   +------+------+   +------+------+   +------+------+   +-------+--------+
            | Q-Cluster 0 |   | Q-Cluster 1 |   | Q-Cluster 2 |   | Q-Cluster 3 |   |  Reasoning     |
            |             |   |             |   |             |   |             |   |  Compression   |
            | 16x16 BDU16 |   |    ...      |   |    ...      |   |    ...      |   |  Engine (RCE)  |
            | tensor tile |   |             |   |             |   |             |   |  KV pages,     |
            | RCU x4      |   |             |   |             |   |             |   |  tiering,      |
            | Vector unit |   |             |   |             |   |             |   |  eviction      |
            | PSUM, 1 MB  |   |             |   |             |   |             |   |                |
            +-------------+   +-------------+   +-------------+   +-------------+   +----------------+
                   |                 |                 |                 |                  |
                ================================== 4 MB shared L2 SRAM ===============================
                                                       |
                                       LPDDR4X-4266 x64 controller + PHY
                                            34 GB/s, 8–16 GB
```

| Parameter | Value |
|---|---|
| Process | 22 nm class (planar bulk or FD-SOI), 0.8 V |
| Clock | 1.0 GHz tensor tiles and clusters |
| Tensor compute | 4 clusters × 16×16 BDU16 × 16 MAC = **16,384 MAC/cycle** |
| Peak, 4-bit × 4-bit (INT4/FP4/INT2S) | **32.8 TOPS dense** |
| Peak, INT8 × 4-bit / INT8 × INT8 | 16.4 / 8.2 TOPS |
| Vector | 4 × 32 FP32/BF16 FMA lanes = 256 GFLOPS |
| Compress | 16 rotate-and-compress units = 256 G elements/s |
| On-chip SRAM | 4 × 1 MB cluster + 4 MB L2 = 8 MB |
| DRAM | LPDDR4X-4266, 64-bit, 34.1 GB/s, 8 or 16 GB |
| Host | PCIe Gen3 x4 (M.2 2280 card), USB 3 for the stand-alone board |
| Control | 1 × RV64GC application core + 4 × RV32IMC cluster sequencers (open source) |
| Die / power (estimate) | ~41 mm²; 2.5 W decode, ~4 W training, 6.7 W all units at peak |

Detailed derivations: `results/perf.md` (performance, area, power) and
`synth/area_report.md` (measured gate counts).

## 3. Number system (summary)

Full specification: [`number-formats.md`](number-formats.md).

* **S1Q block**: 16 elements + one 8-bit UE5M3 scale (2^(e−15)·(1+m/8)).
* Elements: **INT4** (default), **FP4** E2M1 (imported models), **INT2S** (oldest KV tier),
  **INT8** (as two nibbles; sensitive layers).
* Every element decodes to a **5-bit signed integer**. One multiplier type serves all formats.
* **Hadamard rotation** (16-point, adders only) before compression spreads outliers.
* **Stochastic rounding** for gradients.
* **Anchored accumulation**: because scales are metadata, each output accumulates in a 48-bit
  fixed-point register aligned to the known maximum block exponent.

## 4. Q-Cluster

```
                 A blocks (rows)                           B blocks (columns)
   L1 SRAM ---> [edge decoders x16] --q,x,m--+      +--q,x,m-- [edge decoders x16] <--- L1 SRAM
                                             |      |
                                     +-------v------v--------+
                                     |  16 x 16 BDU16 array  |   4096 MAC/cycle
                                     |  each: 16 x (5b x 5b) |
                                     |  + UE5M3 scale mult   |
                                     |  + AACC (48-bit)      |
                                     +-----------+-----------+
                                                 | shadow bank, drained 1 column/cycle
                                     +-----------v-----------+
                                     | 16 x FX->FP32 convert |
                                     +-----------+-----------+
                                                 |
          +----------------+    +----------------v---------------+    +--------------------+
          | PSUM unit      |<-->| Vector unit (32 FP32 lanes)    |--->| RCU x4             |
          | (XACC, combine |    | bias, norms, softmax, GELU,    |    | BFP align -> FWHT16 |
          |  K-split sums) |    | optimizer, RoPE, residuals     |    | -> QUANT16 (+RNG)   |
          +----------------+    +--------------------------------+    +---------+----------+
                                                                                 | compressed
                                                                                 v
                                                                          L1 SRAM / NoC
```

### 4.1 Tensor tile (implemented: `rtl/s1_tile.v`)

* **Output-stationary** R×C array of BDU16s (R = C = 16 in S1, parameterised in RTL).
* Each cycle the tile reads R + C compressed blocks (72 bits each) and performs R·C·16 MACs.
  At 16×16 that is **2.3 kbit of operand traffic for 4096 MACs (0.56 bit/MAC)**.
* **Edge decoding**: blocks are decoded once per row and column (R + C decoder banks),
  then broadcast as 5-bit integers. This saves ~15 % area compared with decoding inside
  every BDU.
* **BDU16** (`rtl/s1_bdu16.v`): 16 × 5×5-bit products, a 4-level adder tree, one UE5M3
  mantissa product. Two pipeline stages. Exact.
* **AACC** (`rtl/s1_aacc.v`): anchored 48-bit accumulator per BDU, holding up to 2^11 blocks
  (K = 32768) without overflow.
* **Drain**: on the last K-block, results are copied to a shadow bank and leave one column per
  cycle through 16 shared FP32 converters (`rtl/s1_fx2fp32.v`), while the array already
  accumulates the next output tile.
* Measured cost (Yosys, unit gates): **785 GE per MAC** including accumulation and output
  conversion, against 1305 GE/MAC for an INT8 MAC with INT32 accumulation in the same flow
  (**1.66× smaller**). A simplified BF16 dot unit is 3× larger than the BDU core.

### 4.2 Rotate-and-compress unit, RCU (implemented: `s1_fwht16.v`, `s1_quant16.v`, `s1_rng.v`)

The RCU turns vector-unit output (FP32/BF16) back into S1Q blocks at 16 elements per cycle:

1. **BFP align**: 16 values are converted to a block-floating 16-bit integer form with a
   shared exponent (an exponent max plus shifters).
2. **FWHT16** (optional): ±1 sign flips from the RNG, then a 4-level butterfly. Two cycles,
   64 adders.
3. **QUANT16**: block max, UE5M3 scale search (16 constant comparisons), reciprocal-ROM
   multiply, round to nearest-even or stochastic, INT4/FP4 encode. Three cycles.
4. The block is written with its scale. The row/column max exponent is updated in the tensor
   descriptor (these are the anchors for the next GEMM).

Four RCUs per cluster (64 elements/cycle) match the output rate of the tile for GEMMs with
K ≥ 64.

### 4.3 Vector unit

32 lanes of FP32 FMA with BF16 load/store, a 2-read/1-write register file, and special
functions (exp2, reciprocal, rsqrt) from table-plus-polynomial units. It runs everything that
is not a GEMM: normalisation, softmax, activations, RoPE, residual adds, and the optimizer
(AdamW on BF16 master weights with stochastic rounding). It is specified, not implemented in
RTL; the area model uses 18 kGE per lane.

### 4.4 PSUM unit

When a GEMM is split along K across clusters (for example for large d_model), the partial
outputs are combined in floating point. This is the one place the general floating
accumulator **XACC** (`rtl/s1_xacc.v`, 38-bit mantissa, verified) is used, because operands
from different clusters share no anchor.

### 4.5 Cluster SRAM and sequencer

1 MB per cluster in 8 banks: A/B operand double buffers, output buffer and vector scratch. A
RV32IMC sequencer per cluster walks the command queue (§7) and programs address generators.
The array, RCU and vector unit run concurrently and are synchronised by hardware semaphores.

## 5. Memory system

| Level | Size | Bandwidth | Content |
|---|---:|---:|---|
| Operand registers | – | 2.3 kbit/cycle per tile | decoded blocks |
| Cluster SRAM | 4 × 1 MB | 4 × 512 B/cycle | tiles of A, B, outputs |
| L2 SRAM | 4 MB | 512 B/cycle | weight panels, KV pages in flight, activations for backward |
| LPDDR4X | 8–16 GB | 34.1 GB/s | everything, compressed |

* **Compression is a bandwidth multiplier.** At 4.5 bits per element, 34 GB/s of LPDDR4X
  carries as many weights as 121 GB/s of BF16 would. Machine balance is 961 ops/byte, so
  training and prefill GEMMs with reasonable blocking are compute-bound.
* **Descriptor-aware DMA** moves whole blocks (data plus scale) and keeps the anchor tables
  coherent.
* **Transposed re-compression.** Training needs W blocked along K for the forward pass and
  along N for dgrad. The DMA reads BF16 master weights transposed and streams them through an
  RCU to produce the second orientation. No transposed copy is ever stored.
* **Activation compression.** Activations saved for the backward pass are written as S1Q
  (4.5 bits instead of 16), which cuts training memory roughly 3.5× for those tensors.

## 6. Reasoning Compression Engine (RCE)

Full specification and measurements: [`reasoning-compression.md`](reasoning-compression.md).

Reasoning models think in long token sequences. At 32K tokens, an 8B-class model's BF16 KV
cache (4.3 GB) is as large as its 4-bit weights, and it must be read for **every** generated
token. The RCE manages the KV cache as compressed, paged, ageing memory:

* **Paged KV**: pages of 16 tokens × all KV heads of a layer, with page tables in L2. Pages are
  allocated, freed and forked (copy-on-write for parallel reasoning branches) per sequence.
* **Precision tiering by age**: the newest window is stored in INT8, then INT4, then INT2S
  (2.5 bits/element). A background job re-compresses pages through the RCUs as they cross tier
  boundaries. Measured: 4.1× smaller than BF16 at +0.26 % loss, whereas compressing every token
  to 2 bits costs 13 %. **Recent tokens need precision; old tokens need presence.**
* **Attention-mass eviction (opt-in)**: the attention unit accumulates the softmax mass each
  key receives. Old pages with the lowest *mean* mass (mass ÷ age) can be evicted to meet a
  budget, and a recent window is always kept. Measured: mean mass beats H2O-style accumulated
  mass, but eviction costs more quality than tiering, so it is off by default.
* **Rotation (per-model option)**: H16 along head_dim before compression. It made no
  measurable difference on the test model, whose strongest key channel is only 2.1× the
  median channel RMS. It is enabled per model when calibration shows outlier channels in K.
* **Result** (model, `results/perf.md`): an 8B model at 32K context drops from 4.29 GB of KV
  cache to 0.69 GB (tiered), and decode speeds up 1.7×. A 3B model can run **16 parallel
  8K-token reasoning traces** in 16 GB at ~94 tokens/s aggregate; in BF16 they do not fit.

## 7. Programming model

The host (or the on-chip RV64 core) writes **commands** into per-cluster queues. Operands are
always tensor descriptors (§6 of number-formats.md).

| Command | Function |
|---|---|
| `GEMM d, a, b [, epilogue]` | compressed GEMM on the tensor tile; epilogue runs on the vector unit (bias, activation, residual) and the RCU (re-compress to the output format) |
| `COMPRESS d, s, fmt, rot, rnd` | BF16/FP32 tensor to S1Q (RCU) |
| `TRANSCOMPRESS d, s` | read transposed and re-compress (training dgrad operand) |
| `VEC op, ...` | vector-unit kernels: norm, softmax, RoPE, AdamW, ... |
| `ATTN q, kvseq, out` | decode/prefill attention against an RCE-managed KV sequence |
| `KV_APPEND seq, k, v` | rotate, compress and append to a sequence's pages |
| `KV_AGE seq` / `KV_EVICT seq, budget` | apply tiering / eviction policy |
| `PSUM d, parts` | combine K-split partial outputs (XACC) |
| `SYNC`, `SIGNAL` | semaphores between queues and the host |

**Software stack (planned)**: a PyTorch device backend exposes `s1_linear` with the exact
semantics of `model/s1/fakequant.py`. Models are therefore trained and evaluated in emulation
first, and the same graph is lowered to S1 commands. Import paths: OCP-MX (MXFP4/MXINT8:
re-scale E8M0 to UE5M3 in the DMA), NVFP4-like FP4 blocks, and BF16 checkpoints (compressed
on the device).

## 8. Training on S1

The S1 training recipe. Every element is implemented by a hardware feature, and the recipe
is emulated end to end in `model/experiments/train_charlm.py`:

| Tensor / GEMM | Format | Rounding | Rotation |
|---|---|---|---|
| Forward: X·Wᵀ | S1Q INT4 × S1Q INT4 | nearest-even | H16 along K |
| dgrad: dY·W | dY: INT4 / W: INT4 (transposed re-compression) | dY stochastic | H16 along N |
| wgrad: dYᵀ·X | INT4 × INT4, blocked along tokens | dY stochastic | random-sign H16 along tokens |
| LM head, embeddings | INT8 (nibble passes) | nearest / stochastic | – |
| Attention scores / values | INT8 | nearest | – |
| Master weights | BF16 | stochastic on update | – |
| Adam moments | BF16 | nearest | – |
| Saved activations | S1Q INT4 | nearest | H16 |

Measured on a 4-layer byte-level transformer, 1000 steps, same data order
(`results/train_charlm.md`):

| Recipe | Val loss vs FP32 |
|---|---:|
| FP32, second seed (run-to-run noise) | −0.4 % |
| **S1 recipe** | **+3.9 %** |
| S1 with FP32 instead of BF16 master weights | +4.0 % |
| S1 without stochastic rounding | +4.1 % |
| S1 with FP4 instead of INT4 elements | +4.7 % |
| S1 without Hadamard rotation | +4.7 % |
| Naive MXFP4 (power-of-two /32, nearest, no rotation, FP32 master) | +8.0 % |

What this shows:
* S1 **halves the loss gap** of a naive 4-bit recipe.
* BF16 master weights with stochastic rounding cost nothing measurable, which saves
  2 bytes/param over an FP32 master.
* INT4 beats FP4 in training too, and rotation is worth about 0.8 % (twice the seed noise).
* The stochastic-rounding effect is within noise at this scale and step count.
* The remaining ~4 % comes from the 4-bit GEMMs themselves. S1 can trade throughput for
  accuracy by running chosen layers in INT8 (½ or ¼ rate) or by finishing training with an
  INT8 phase.

Throughput (model, 40 % utilisation): ~7,900 tokens/s for a 125M model (Chinchilla-optimal
pre-training in ~3.6 days on one chip), ~3,600 tokens/s for 350M (~3 days on 8 chips), and
LoRA fine-tuning of an 8B model at ~360 tokens/s (31M tokens/day) with the frozen base in
5 GB.

## 9. Inference on S1

* **Prefill** is compute-bound: ~6,000 / 2,100 / 990 prompt tokens/s for 1B / 3B / 8B at 4K.
* **Decode** is memory-bound: 32 / 13 / 6 tokens/s at batch 1 and short context. At long
  reasoning context, KV compression decides speed: an 8B model at 32K gets 3.1 tokens/s with a
  BF16 cache and 5.3 tokens/s with the tiered cache.
* **Batching** amortises weight reads; tiered KV is what lets large batches fit.

## 10. Physical design and product

### 10.1 Area (estimate, 22 nm class)

| Block | mm² |
|---|---:|
| Tensor tiles | 10.7 |
| SRAM (8 MB) | 12.8 |
| LPDDR4X PHY + controller | 5.0 |
| Vector units | 1.9 |
| NoC / DMA / RCE | 1.7 |
| RCUs | 1.4 |
| PCIe + USB | 2.6 |
| CPU complex | 1.5 |
| I/O ring | 3.0 |
| **Total** | **≈ 41** |

At a planning assumption of $3,500 per 300 mm wafer and D0 = 0.1/cm²: ~1,600 gross dies,
~96 % yield, **≈ $2.2 per good die** before packaging and test.

### 10.2 Power (estimate)

| Scenario | Power |
|---|---:|
| Idle | 1.3 W |
| Decode (memory-bound) | 2.5 W |
| Training (40 % MAC utilisation) | 3.6 W |
| Prefill | 3.9 W |
| All units at peak | 6.7 W |

This fits an M.2 2280 card (with a power cap near 7 W) or a passively cooled single-board
computer.

### 10.3 Products and bill of materials (planning ranges, verify with quotes)

| Item | S1 M.2 card | S1 dev board |
|---|---|---|
| S1 die, FCBGA package, test | $6–10 | $6–10 |
| LPDDR4X | 8 GB (2 packages) | 16 GB (4 packages) |
| PMIC, clocking, PCB | $8–12 | $15–25 incl. USB-C, Ethernet PHY, microSD |
| Host interface | PCIe Gen3 x4 | USB 3 device + stand-alone Linux on the RV64 core |

DRAM is the largest and most volatile cost item, which is one more reason S1 spends its
silicon on making every byte go further.

## 11. Budget path: from zero silicon to production

| Phase | What | Rough cost | Validates |
|---|---|---|---|
| 0 | This repository: golden model, RTL, experiments | – | numerics, datapath correctness |
| 1 | FPGA prototype on a low-cost SoC-FPGA board: one 8×8 tile (1024 MAC) + RCU at ~200 MHz, ARM host as the control core | ≈ $300 board | dataflow, compiler, end-to-end models at small scale |
| 2 | Open-PDK shuttle test chip (130/180 nm): BDU array + AACC + QUANT16, no DRAM PHY | ≈ $10–20k | silicon behaviour of the arithmetic, toolflow |
| 3 | 22 nm MPW: one Q-Cluster + RCE, LPDDR via FPGA bridge | low hundreds of k$ | timing at 1 GHz, power, SRAM |
| 4 | Full S1 tape-out | low single-digit M$ (masks + LPDDR/PCIe IP) | product |

The datapath is small enough that phases 1–2 need no commercial IP at all.

## 12. Implementation status

| Component | Status |
|---|---|
| Number formats, golden model | done: `model/s1/hw.py`, 20 unit tests |
| Fast emulation for training/inference studies | done: `model/s1/fakequant.py` |
| Element decode, edge decoder | RTL done, verified |
| BDU16 | RTL done, verified (6,000 vectors) |
| AACC + FP32 converter | RTL done, verified (15,000 steps) |
| XACC (partial-sum unit) | RTL done, verified (10,000 steps) |
| FWHT16 | RTL done, verified (2,000 vectors) |
| QUANT16 + RNG | RTL done for INT4/FP4, verified (8,000 vectors incl. stochastic rounding); INT2S/INT8 encode specified |
| Tensor tile (edge decode, BDU array, AACC, drain) | RTL done, verified (200 GEMM tiles, all formats) |
| Gate-level area | Yosys flow done (`make synth`) |
| BFP aligner, vector unit, PSUM control, sequencer | specified |
| RCE (paging, tiering, eviction) | specified; policies measured in emulation (`model/experiments/kv_compress.py`) |
| NoC, DMA, SRAM, LPDDR, PCIe, CPU | specified (licensed / open-source IP) |
| Timing closure, physical design | not started |

## 13. Design decisions and rejected alternatives

Each decision below was taken on measured data from this repository.

| Decision | Alternative rejected | Evidence |
|---|---|---|
| INT4 + Hadamard as the default element | FP4 E2M1 default | Rotated blocks are near-Gaussian; INT4 beats FP4 by 0.7–6 dB after rotation, and S1's default beats an NVFP4-like format by 0.2–3.5 dB at equal storage (`results/formats_snr.md`) |
| UE5M3 block scale | power-of-two E8M0 (OCP MX) | +2.9–3.0 dB SNR for +17 % BDU area |
| 16-element blocks | 32-element | finer scales track local magnitude; 1 scale byte per 16 = 0.5 bit/element |
| Anchored fixed-point accumulation in the tile | floating accumulator per BDU (XACC) | XACC was 29 % of the BDU+accumulator area; AACC is 3.5× smaller (`synth/area_report.md`) |
| Decode at the tile edge | decode inside each BDU | 902 GE per decoder bank; R+C banks instead of 2·R·C |
| One multiplier type (5×5 signed) for all formats | separate FP4 / INT4 / INT8 datapaths | INT8 by nibble passes, no dead silicon |
| Spend compression effort on the KV cache | entropy-code 4-bit weights | 4-bit codes have 3.6–3.9 bits of entropy, so only a 3–8 % gain; the KV cache compresses ≈6× at 32K tokens with tiering |
| Tier the KV cache by age; eviction opt-in | uniform 2-bit KV, or aggressive eviction | uniform INT2S: +13 % loss; tiered 8/4/2: +0.26 %; 50 % eviction: +6–8 % (`results/kv_compress.md`) |
| BF16 master weights with stochastic rounding | FP32 master | no measurable loss difference (+3.9 % vs +4.0 %), 2 bytes/param less |
| LPDDR4X, 22 nm | HBM, 5/7 nm | cost; compression recovers the bandwidth |

## 14. Risks and open questions

* **Training quality**: on the test model the S1 recipe is 3.9 % behind FP32 in validation loss
  after 1000 steps (naive MXFP4: 8 %). The low-precision training literature reports the same
  ingredients (fine block scales, Hadamard rotation, stochastic rounding, a few high-precision
  layers) working at billions of parameters, but S1 must re-validate on larger and longer runs
  (phase 1, FPGA). The fallback is INT8 for selected layers at ½–¼ rate.
* **Anchor maintenance**: anchors must be updated whenever a tensor is written. The
  accumulator flags violations (`ovf`) and the runtime falls back to the PSUM path.
* **Eviction policy**: eviction cost 1–8 % loss in our measurements and can hurt tasks that
  need exact recall of rare early tokens. It is opt-in per sequence; tiering alone gives ≈6×
  compression at 32K tokens.
* **Scale rounding**: S1 rounds the block scale *up* (no element ever clips). An NVFP4-like
  format that rounds its E4M3 scale to nearest (allowing slight saturation) measured 0.4–1.2 dB
  better than S1's FP4 mode. Whether nearest-rounded scales also help INT4 is an open item.
  The change would be confined to the QUANT16 scale search.
* **Area numbers** come from technology-independent unit-gate synthesis plus stated density
  assumptions. Expect ±30 % until a real-library synthesis is done.

# S1 number formats

S1 computes on **compressed numbers end to end**: weights, activations, gradients and the KV
cache stay in a 2–8-bit block format in DRAM, in SRAM, on the network-on-chip and inside the
multiplier array. Values are decompressed only at the accumulator and at the vector unit.
This document is the bit-level contract between the compiler, the golden model
(`model/s1/hw.py`) and the RTL (`rtl/`).

## 1. The S1Q block

An **S1Q block** is 16 elements that share one 8-bit scale:

```
 +-------------------------------------------+---------+
 | 16 element codes (2, 4 or 8 bits each)    | scale   |
 +-------------------------------------------+---------+
   64 bits for 4-bit elements                  8 bits (UE5M3)
```

| Element format | Bits | Code to q (integer)           | Element value  | Stored bits/elem |
|---|---:|---|---|---:|
| `INT4`  | 4 | q = sext(code), -8..7 (encoder emits -7..7) | q       | 4.5 |
| `FP4`   | 4 | E2M1: q = ±{0,1,2,3,4,6,8,12}               | q / 2   | 4.5 |
| `INT2S` | 2 | q = 2·code − 3 ∈ {−3,−1,1,3}                | q / 2   | 2.5 |
| `INT8`  | 8 | two nibbles: `S4H` (signed high), `U4` (unsigned low) | 16·q_hi + q_lo | 8.5 |

**Design rule: every element format decodes to a 5-bit signed integer `q ∈ [−16, 15]`.**
The power-of-two factor (`/2` for FP4 and INT2S, `×16` for an INT8 high nibble) moves to the
block-exponent path. So the multiplier array has exactly one kind of multiplier, a
5×5-bit signed integer multiplier, and every format and every mix of formats runs on it:

| Operand pair | Passes through the array | Relative rate |
|---|---:|---:|
| 4-bit × 4-bit (INT4, FP4, mixed) | 1 | 1 |
| INT2S × anything 4-bit | 1 | 1 |
| INT8 × 4-bit | 2 (high and low nibble) | 1/2 |
| INT8 × INT8 | 4 | 1/4 |

`model/tests/test_model.py::test_int8_by_nibbles` checks that four nibble passes reproduce an
exact INT8 dot product.

## 2. The UE5M3 block scale

```
  7      3 2    0
 +--------+------+
 |  e(5)  | m(3) |      s = 2^(e−15) · (1 + m/8) = (8 + m) · 2^(e−18)
 +--------+------+      range 2^−15 … 1.875·2^16, no special values
```

Scales are always positive, so the sign bit of an FP8 E4M3 scale is wasted. S1 spends it on
exponent range instead: **U**nsigned **E5M3**. There are no NaN or Inf codes. A block of all
zeros is just zero elements.

**Why not power-of-two (E8M0) scales, as in OCP MX?** With a power-of-two scale the block
maximum lands anywhere in a 2:1 range below the grid maximum, which wastes about half a bit
on average. Three mantissa bits narrow that to 1.125:1. Measured (`results/formats_snr.md`):
UE5M3 gives **+2.9 to +3.0 dB SNR** (half an effective bit) over a power-of-two scale at the
same storage, on every tensor population tested. It costs **+17 % BDU area**
(`synth/area_report.md`), because the scale needs one 4×4-bit multiply plus one 14×8-bit multiply per 16 MACs. A tensor-level power of
two (the *tensor exponent* in the descriptor) covers the rest of the dynamic range, for
example for gradients.

**Scale selection** (encoder): the smallest UE5M3 value `s` with `QMAX·s ≥ max|x|`, where QMAX
= 7 (INT4), 6 (FP4), 1.5 (INT2S) or 127 (INT8). No element ever clips (except when the scale
saturates at the top of its range). The RTL finds `s` without a divider. It normalises
`amax` to 8 bits plus a sticky bit, so the search becomes 16 constant comparisons
(`hw.choose_scale_lzc`, proven equal to the reference definition in the tests). The QUANT16
RTL implements the INT4 and FP4 encoders; the INT2S and INT8 encoders (needed by the KV tiers
and INT8 layers) are the same structure with different constants. They are specified and
emulated, but not yet in RTL.

## 3. Rotation: the 16-point Hadamard

Before compression, the encoder can rotate each 16-element block by `H16·D/4`, where H16 is the
Sylvester Walsh–Hadamard matrix and D is a diagonal of ±1 signs. Both operands of a GEMM are
rotated the same way along the reduction dimension:

```
(x·D·H/4) · (w·D·H/4)ᵀ = x·D·(H·Hᵀ/16)·D·wᵀ = x·wᵀ
```

So the product is unchanged, but outliers are spread over the block before 4-bit rounding.
16 is a power of 4, so the 1/4 normalisation is an exact exponent shift: the rotation unit is
64 adders and has no multipliers. Measured gain for INT4 (`results/formats_snr.md`): **+6.5 dB**
with outlier channels, **+3.4 dB** on heavy-tailed (Student-t) data, **+1.5 dB** on the real
activations and **+0.6 dB** on the real gradients of the test model, and −0.3 dB on its
well-behaved weights. That is why rotation is a per-tensor descriptor bit.

With rotation, **INT4 beats FP4 by 0.7–6 dB**: rotated blocks are close to Gaussian, and a
uniform grid with a fine scale fits a Gaussian better than E2M1. That is why S1's default
element is INT4 and FP4 is kept for imported models.

| Format (4-bit class) | bits/elem | Gaussian | Outlier channels | Model activations | Model gradients |
|---|---:|---:|---:|---:|---:|
| MXFP4 (OCP: FP4, /32, E8M0) | 4.25 | 18.8 | 15.2 | 18.1 | 18.1 |
| NVFP4-like (FP4, /16, E4M3) | 4.50 | 20.4 | 20.9 | 20.5 | 20.7 |
| **S1 INT4 + H16 (/16, UE5M3)** | 4.50 | **20.7** | **24.4** | **20.9** | **21.0** |

Random signs D (from the RNG) are used for the weight-gradient GEMM in training, where the
reduction runs over tokens.

## 4. Rounding

| Mode | Use | Definition |
|---|---|---|
| Nearest-even | weights, activations | 9 fraction bits + sticky bit, ties to even |
| Stochastic | gradients, BF16 master-weight updates | add a 10-bit uniform random dither before truncation (unbiased) |

Each compressor lane has its own 32-bit xorshift generator (about 100 XOR gates). FP4
rounding uses the local grid step (0.5 / 1 / 2), so stochastic rounding is unbiased on the
non-uniform E2M1 grid too (`test_quant16_stochastic_is_unbiased`).

## 5. Arithmetic: block dot product and anchored accumulation

For one block pair the BDU computes, **exactly**:

```
Σ a_i·b_i = v · 2^e,   v = (Σ qa_i·qb_i)·(8+ma)(8+mb)   (21-bit signed)
                        e = xa + xb − 36                  (xa = ea + format offset)
```

Across K, the tile accumulates in **anchored fixed point**. Block scales are metadata. The
compressor records the maximum effective block exponent of every row and every column of a
tensor in its descriptor, so before a GEMM tile starts, every block product of output (r, c)
is known to satisfy `e ≤ eref = xmax_a[r] + xmax_b[c] − 36`. The accumulator is then just

```
acc += (v << 16) >>> (eref − e)          48-bit integer, result = acc · 2^(eref − 16)
```

That is one shifter and one adder: no exponent comparison, no leading-zero count and no
renormalisation per step. It is **3.5× smaller** than a floating accumulator (XACC,
`synth/area_report.md`). Truncation error is under 2^(eref−16) per block, so it is far below
FP32 accumulation error for any practical K. One shared converter per tile row produces
IEEE FP32 (round to nearest even) while the tile drains.

The general floating accumulator (`s1_xacc`, 38-bit mantissa) is still used where no anchor
exists: in the partial-sum unit that combines GEMM slices from different clusters.

## 6. Tensor descriptor

Every compressed tensor in memory has a descriptor:

| Field | Bits | Meaning |
|---|---:|---|
| base address, shape, strides | – | layout; blocks always run along the reduction dimension |
| element format | 3 | INT4 / FP4 / INT2S / INT8 |
| tensor exponent | 8 | power of two applied to every scale (dynamic range) |
| rotation | 2 | none / H16 / D·H16 (+ RNG seed id) |
| row/column xmax table | 8 per row | anchors for the tile accumulators |

## 7. Verification

| Check | Where |
|---|---|
| Decode tables, BDU exactness against rational arithmetic | `model/tests/test_model.py` |
| XACC / AACC error bounds, FP32 rounding against numpy | `model/tests/test_model.py` |
| Scale search equivalence (LZC version against definition), error bounds, SR unbiasedness | `model/tests/test_model.py` |
| RTL against the golden model, bit-exact: 6k BDU, 15k AACC, 10k XACC, 2k FWHT, 8k QUANT, 200 GEMM tiles | `tb/`, `make test` |
| Fault injection: altered RTL constants are detected by the testbenches | see `tb/README.md` |

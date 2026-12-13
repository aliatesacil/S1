# RTL verification

Every RTL block is checked **bit-exactly** against the Python golden model in
`model/s1/hw.py`:

```
make test        # pytest on the golden model, then generate vectors and run all testbenches
make lint        # Verilator -Wall
```

`gen_vectors.py` drives the golden model and writes one hex file per block to `build/vec/`.
Each testbench streams the vectors through the RTL at one vector per cycle (pipelined blocks)
and compares every output.

| Testbench | DUT | Vectors | What is covered |
|---|---|---:|---|
| `tb_bdu16.v` | `s1_decode16` ×2 + `s1_bdu16` | 6,000 | all 25 element-format pairs, extreme codes, scale codes 0x00/0xFF |
| `tb_aacc.v` | `s1_aacc` + `s1_fx2fp32` | 15,016 steps | anchored accumulation, deep right shifts, anchor violation flag, FP32 rounding |
| `tb_xacc.v` | `s1_xacc` | 10,024 steps | floating accumulation, exact cancellation, zero inputs, wild exponents |
| `tb_fwht16.v` | `s1_fwht16` | 2,000 | random sign masks, full-scale inputs |
| `tb_rng.v` | `s1_rng` | 301 states | seeding and xorshift sequence for all 16 lanes |
| `tb_quant16.v` | `s1_quant16` | 8,000 | INT4/FP4, nearest/stochastic, every scale mantissa ≥ 185 times, zero blocks, scale saturation at both ends, outliers |
| `tb_tile.v` | `s1_tile` (4×4) | 200 GEMM tiles | end-to-end compressed GEMMs, K = 1–12 blocks, all formats incl. INT8 nibbles, drain timing |

## Testing the tests

`make faults` (tb/fault_injection.py) puts each fault below into a copy of the RTL. The
listed testbenches must fail on the faulty copy. All of them do:

| Injected fault | Caught by (mismatches) |
|---|---|
| reciprocal ROM entry 5041 → 5040 (`s1_quant16`) | tb_quant16 (2) |
| sticky bit dropped from nearest-even rounding | tb_quant16 (42) |
| scale search ignores the sticky bit | tb_quant16 (135) |
| INT8 high-nibble exponent offset 4 → 3 (`s1_decode16`) | tb_bdu16 (2,132), tb_tile (324) |
| FP4 decode value 6 → 7 (`s1_decode`) | tb_bdu16 (1,762), tb_tile (281) |
| BDU exponent bias 36 → 35 | tb_bdu16 (6,000) |
| AACC arithmetic shift made logical | tb_aacc (14,107), tb_tile (720) |
| FP32 converter rounds ties up | tb_aacc (41) |
| XACC FP32 view rounds ties up | tb_xacc (12) |
| XACC alignment shift saturates at 31 instead of 63 | tb_xacc (7,390) |
| FWHT butterfly operand order swapped | tb_fwht16 (2,000) |
| xorshift shift 17 → 15 | tb_rng (300) |

The reciprocal-ROM fault was first **missed**: the random vectors almost never produced that
scale mantissa. The generator now spreads block magnitudes log-uniformly and asserts that
every (format, scale mantissa) pair occurs at least 100 times. It is still the hardest fault to
see (2 mismatches), because a 2·10⁻⁴ relative error in the reciprocal only changes rounding
decisions that fall very close to a tie.
